"""
python -u 02_remove_inverse_permute.py 2>&1 | tee remove_inverse_permute.log
"""
import numpy as np
import tvm
from tvm import relax
from tvm.relax import script as R
from tvm.relax.dpl import is_op, rewrite_call, wildcard
from tvm.script import ir_module


@ir_module
class Examples:
    @R.function # 互逆消除
    def inverse(x: R.Tensor((2, 3, 4), "float32")) -> R.Tensor((2, 3, 4), "float32"):
        with R.dataflow():
            first = R.permute_dims(x, axes=[1, 2, 0])
            out = R.permute_dims(first, axes=[2, 0, 1])
            R.output(out)
        return out

    # ----- 以下是两个反例 -----
    @R.function # 不互逆时保留原计算，验证 Pass 不会仅凭“输入输出 shape 相同”就错误消除算子
    def same_shape(x: R.Tensor((2, 2, 2), "float32")) -> R.Tensor((2, 2, 2), "float32"):
        with R.dataflow():
            first = R.permute_dims(x, axes=[1, 2, 0])
            out = R.permute_dims(first, axes=[1, 2, 0])
            R.output(out)
        return out

    @R.function
    def shared( # 共享中间结果，共享值仍有使用者时应保留生产它的计算
        x: R.Tensor((2, 3, 4), "float32"),
    ) -> R.Tuple(R.Tensor((2, 3, 4), "float32"), R.Tensor((3, 4, 2), "float32")):
        with R.dataflow():
            first = R.permute_dims(x, axes=[1, 2, 0])
            out = R.permute_dims(first, axes=[2, 0, 1])
            doubled = R.add(first, first)
            R.output(out, doubled)
        return (out, doubled)


# DPL 模式：从计算图中提取出 source -> inner -> outer 这种连续两次转置的结构
source = wildcard() # 匹配上游任意表达式
inner = is_op("relax.permute_dims")(source) # 匹配内层转置调用
outer = is_op("relax.permute_dims")(inner) # 匹配外层转置调用

def observe(call, matches):
    print("source:", matches[source].name) # x
    print("inner op:", matches[inner].op.name) # relax.permute_dims
    print("outer op:", call.op.name) # relax.permute_dims
    return call

# 属性提取
def explicit_axes(call):
    axes = call.attrs.axes
    # 从 IR 节点中把具体的转置轴参数 axes 抽成普通的 Python 元组
    return None if axes is None else tuple(int(axis) for axis in axes)

# 合法性判定
def are_inverse(p, q):
    if p is None or q is None:
        return False
    identity = tuple(range(len(p))) # 表示原来的轴顺序
    if tuple(sorted(p)) != identity or tuple(sorted(q)) != identity:
        return False
    # q 选择的是第一次转置后的轴，对应原输入的轴号为 p[q[j]]
    # 当且仅当对所有位置 j 都有 p[q[j]] == j 即复合置换等于恒等置换 identity = (0, 1, ..., n-1)）时，两次转置才真正互逆
    return tuple(p[axis] for axis in q) == identity


# 把普通的 Python 函数 remove_inverse_permute 包装成了一个可调用的 Pass 工厂对象，函数签名必须固定为 (func, mod, ctx)
# func：当前正在遍历的 relax.Function（比如 inverse、same_shape、shared 会依次被传入）
# _mod：整个 IRModule（当前未用到，加下划线忽略）
# _ctx：Pass 上下文 PassContext（当前未用到）
@relax.transform.function_pass(opt_level=0, name="RemoveInversePermute")
def remove_inverse_permute(func, _mod, _ctx):
    # 第一个参数 call：它是计算图中最外层匹配到的那个 relax.Call IR 节点 R.permute_dims(first, axes=[2, 0, 1])
    # 第二个参数 matches：本质是一个字典，映射关系为 {模式对象 (DFPattern) : 实际匹配到的 IR 节点 (Expr)}
    # 也就是说 matches[outer] 等于 call 本身, matches[inner] 对应内层的 relax.Call 节点 R.permute_dims(x, axes=[1, 2, 0]
    def replace(call, matches):
        # 1. 从 matches 字典取出内层 Call 节点，提取它的 axes -> (1, 2, 0)
        p = explicit_axes(matches[inner])
        # 2. 直接从外层 Call 节点提取它的 axes -> (2, 0, 1)
        q = explicit_axes(call)

        if are_inverse(p, q):
            # 3. 如果满足互逆：返回最原始的输入节点 x (即 matches[source])
            # rewrite_call 会用这个返回值替换掉原本的 call
            # 于是原来的 out = R.permute_dims(first, ...) 变成了 out = x
            return matches[source] # x

        # 4. 不满足互逆（如 same_shape 函数）：原封不动把外层 call 还回去，图不做修改
        return call

    # 当代码执行到 rewrite_call 时，tvm 会自动遍历 func 里的每一条绑定语句（即 first = ... 和 out = ...）
    # 当匹配到 outer 描述的模式结构时，自动调用 replace(call, matches)
    # 若满足 are_inverse(p, q)，直接返回 matches[source] 跳过两层转置；否则原样返回 call
    # 这样就可以跳过这两次冗余的转置操作
    return rewrite_call(outer, replace, func)

# 统计每个函数体中 permute_dims 算子的出现次数
def count_permutes(mod, name):
    return mod[name].script().count("R.permute_dims(")

# 启动 cpu 编译
def make_vm(mod):
    return relax.VirtualMachine(tvm.compile(mod, target="llvm"), tvm.cpu(0))

# 运行时检查
def check_execution(vm, x, cube):
    value = tvm.runtime.tensor(x)
    np.testing.assert_array_equal(vm["inverse"](value).numpy(), x)

    expected = cube.transpose(2, 0, 1)
    assert not np.array_equal(expected, cube)
    actual = vm["same_shape"](tvm.runtime.tensor(cube)).numpy()
    np.testing.assert_array_equal(actual, expected)

    first = x.transpose(1, 2, 0)
    out, doubled = vm["shared"](value)
    np.testing.assert_array_equal(out.numpy(), x)
    np.testing.assert_array_equal(doubled.numpy(), first + first)


def main():
    print("===== Before =====")
    print(Examples.script())
    rewrite_call(outer, observe, Examples["inverse"])

    # TVM 会自动遍历 Examples 模块里的每一个函数，分别调用 remove_inverse_permute(func, ...)，
    # 并把返回的新函数重新组装成一个新的 IRModule 赋值给 rewritten
    rewritten = remove_inverse_permute(Examples)
    optimized = relax.transform.DeadCodeElimination()(rewritten)
    print("===== After rewrite =====")
    print(rewritten.script())
    print("===== After DCE =====")
    print(optimized.script())

    # 用同一批输入分别运行原图和优化图，再检查错误输入 shape 是否仍被拒绝
    for name, expected in [("inverse", 0), ("same_shape", 2), ("shared", 1)]:
        before = count_permutes(Examples, name)
        after_rewrite = count_permutes(rewritten, name)
        after_dce = count_permutes(optimized, name)
        assert before == 2 and after_dce == expected
        print(f"{name}: permute_dims {before} -> {after_rewrite} -> {after_dce}")

    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    cube = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    before_vm = make_vm(Examples)
    after_vm = make_vm(optimized)
    check_execution(before_vm, x, cube)
    check_execution(after_vm, x, cube)
    print("CPU correctness before and after: PASS")

    wrong = tvm.runtime.tensor(x.reshape(2, 4, 3))
    for label, vm in [("Before", before_vm), ("After", after_vm)]:
        try:
            vm["inverse"](wrong)
        except (ValueError, RuntimeError) as error:
            print(f"{label}: wrong input shape rejected ({type(error).__name__})")
        else:
            raise AssertionError(f"{label}: expected wrong input shape to be rejected")


if __name__ == "__main__":
    main()
