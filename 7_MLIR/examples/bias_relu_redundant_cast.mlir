module {
    func.func @bias_relu(%a: tensor<2x3xf32>, %b: tensor<3xf32>) -> tensor<2x3xf32> {
        %zero = arith.constant 0.0 : f32 // %zero 是一个 f32 标量，后面每个位置的 ReLU 都使用它
        %init = tensor.empty() : tensor<2x3xf32> // 后面的计算需要一个给出结果 shape、类型及初始目的值的张量，tensor.empty 提供这个张量，但其元素内容未指定，不能当作零初始化, 不能直接把 %init 等同为已经分配好的一块物理内存，也不能提前认定结果一定与它共用同一地址。存储怎样准备，留到实际转换阶段沿同一个结果观察
        %out = linalg.generic { // linalg.generic 按给定下标关系遍历张量位置，并在每个位置套用后面的一段标量计算
            indexing_maps = [
                affine_map<(i, j) -> (i, j)>, // 第1个操作数 %a -> a[i, j]
                affine_map<(i, j) -> (j)>,    // 第2个操作数 %b -> b[j]（只用列号 j = 按列广播）
                affine_map<(i, j) -> (i, j)>  // 第3个操作数 %init -> out[i, j]
            ],
            iterator_types = ["parallel", "parallel"] // 两个逻辑迭代维度没有迭代间的归约依赖
        } ins(%a, %b : tensor<2x3xf32>, tensor<3xf32>)
            outs(%init : tensor<2x3xf32>) {
                // 以下是一个 Region，单个 f32 标量
                ^bb0(%a_elem: f32, %b_elem: f32, %old: f32): // 块参数是是三个位置上的标量，而不是原先的三个完整张量
                    %sum = arith.addf %a_elem, %b_elem : f32
                    %relu = arith.maximumf %sum, %zero : f32
                    linalg.yield %relu : f32 // linalg.yield 交出一次位置计算的标量结果，yield 不代表函数结束
            } -> tensor<2x3xf32>
        return %out : tensor<2x3xf32> // return 把 linalg.generic 得到的整个张量返回给函数调用者
    }

    func.func @main() {
        // 两个输入
        %a = arith.constant dense<[[-3.0, 0.0, 2.0], [4.0, -5.0, 1.0]]> : tensor<2x3xf32>
        %b = arith.constant dense<[1.0, -2.0, 3.0]> : tensor<3xf32>

        // 构造一处待消除的冗余往返转换：Ranked(2x3) -> Unranked(*) -> Ranked(2x3)
        %a_erased = tensor.cast %a : tensor<2x3xf32> to tensor<*xf32>
        %a_back = tensor.cast %a_erased : tensor<*xf32> to tensor<2x3xf32>
        %result = func.call @bias_relu(%a_back, %b) : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2x3xf32>
        // 打印输出
        %printable = tensor.cast %result : tensor<2x3xf32> to tensor<*xf32>
        func.call @printMemrefF32(%printable) : (tensor<*xf32>) -> ()
        return
    }

    func.func private @printMemrefF32(tensor<*xf32>) attributes {llvm.emit_c_interface}
}