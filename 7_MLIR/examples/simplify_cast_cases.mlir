module {
    // 正例 1：Ranked(2x3) -> Unranked(*) -> Ranked(2x3)，且内层无其他使用者
    func.func @positive_roundtrip(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %erased = tensor.cast %x : tensor<2x3xf32> to tensor<*xf32>
        %back = tensor.cast %erased : tensor<*xf32> to tensor<2x3xf32>
        return %back : tensor<2x3xf32>  // 返回 %x
    }

    // 正例 2：内层 %erased 同时传给打印函数（共享使用者）
    func.func @positive_shared_user(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %erased = tensor.cast %x : tensor<2x3xf32> to tensor<*xf32>
        func.call @printMemrefF32(%erased) : (tensor<*xf32>) -> ()
        %back = tensor.cast %erased : tensor<*xf32> to tensor<2x3xf32>
        return %back : tensor<2x3xf32>  // 返回 %x
    }

    // 反例 1：中间仍是 Unranked，但起点 (2x3) != 终点 (?x3)
    func.func @negative_endpoint_mismatch(%x: tensor<2x3xf32>) -> tensor<?x3xf32> {
        %erased = tensor.cast %x : tensor<2x3xf32> to tensor<*xf32>
        %back = tensor.cast %erased : tensor<*xf32> to tensor<?x3xf32>
        return %back : tensor<?x3xf32>  // // 返回 %back
    }

    // 反例 2：首尾相同 (?x3)，但中间收紧为 (2x3)，施加了维度约束
    func.func @negative_middle_tightening(%x: tensor<?x3xf32>) -> tensor<?x3xf32> {
        %tight = tensor.cast %x : tensor<?x3xf32> to tensor<2x3xf32>
        %back = tensor.cast %tight : tensor<2x3xf32> to tensor<?x3xf32>
        return %back : tensor<?x3xf32>  // 返回 %x
    }

    // 反例 3：只有单次 cast，输入 %x 不是由另一个 tensor.cast 产生的
    func.func @negative_single_cast(%x: tensor<2x3xf32>) -> tensor<*xf32> {
        %erased = tensor.cast %x : tensor<2x3xf32> to tensor<*xf32>
        return %erased : tensor<*xf32>  // 返回 %erased
    }

    func.func private @printMemrefF32(tensor<*xf32>) attributes {llvm.emit_c_interface}

}