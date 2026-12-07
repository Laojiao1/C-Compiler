// RUN: %mini_opt --mini-simplify-cast %s | %filecheck %s

module {
    // 正例 1：Ranked(2x3) -> Unranked(*) -> Ranked(2x3)，无共享使用者
    // CHECK-LABEL: func.func @positive_roundtrip(
    // CHECK-SAME: %[[ARG:.*]]: tensor<2x3xf32>) -> tensor<2x3xf32>
    // CHECK-NOT: tensor.cast
    // CHECK-NEXT: return %[[ARG]] : tensor<2x3xf32>
    func.func @positive_roundtrip(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %erased = tensor.cast %x : tensor<2x3xf32> to tensor<*xf32>
        %back = tensor.cast %erased : tensor<*xf32> to tensor<2x3xf32>
        return %back : tensor<2x3xf32>
    }

    // 正例 2：内层 %erased 同时被打印函数使用（共享使用者）
    // CHECK-LABEL: func.func @positive_shared_user(
    // CHECK-SAME: %[[ARG:.*]]: tensor<2x3xf32>) -> tensor<2x3xf32>
    // CHECK-NEXT: %[[ERASED:.*]] = tensor.cast %[[ARG]] : tensor<2x3xf32> to tensor<*xf32>
    // CHECK-NEXT: call @printMemrefF32(%[[ERASED]]) : (tensor<*xf32>) -> ()
    // CHECK-NOT: tensor.cast
    // CHECK-NEXT: return %[[ARG]] : tensor<2x3xf32>
    func.func @positive_shared_user(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %erased = tensor.cast %x : tensor<2x3xf32> to tensor<*xf32>
        func.call @printMemrefF32(%erased) : (tensor<*xf32>) -> ()
        %back = tensor.cast %erased : tensor<*xf32> to tensor<2x3xf32>
        return %back : tensor<2x3xf32>
    }

    // 反例 1：端点类型不相等（2x3 != ?x3），本规则必须拒绝改写
    // CHECK-LABEL: func.func @negative_endpoint_mismatch(
    // CHECK-SAME: %[[ARG:.*]]: tensor<2x3xf32>) -> tensor<?x3xf32>
    // CHECK-NEXT: %[[C1:.*]] = tensor.cast %[[ARG]] : tensor<2x3xf32> to tensor<*xf32>
    // CHECK-NEXT: %[[C2:.*]] = tensor.cast %[[C1]] : tensor<*xf32> to tensor<?x3xf32>
    // CHECK-NEXT: return %[[C2]] : tensor<?x3xf32>
    func.func @negative_endpoint_mismatch(%x: tensor<2x3xf32>) -> tensor<?x3xf32> {
        %erased = tensor.cast %x : tensor<2x3xf32> to tensor<*xf32>
        %back = tensor.cast %erased : tensor<*xf32> to tensor<?x3xf32>
        return %back : tensor<?x3xf32>
    }

    // 反例 2：首尾相同但中间收紧为 2x3（非 Unranked），本规则必须拒绝改写
    // CHECK-LABEL: func.func @negative_middle_tightening(
    // CHECK-SAME: %[[ARG:.*]]: tensor<?x3xf32>) -> tensor<?x3xf32>
    // CHECK-NEXT: %[[C1:.*]] = tensor.cast %[[ARG]] : tensor<?x3xf32> to tensor<2x3xf32>
    // CHECK-NEXT: %[[C2:.*]] = tensor.cast %[[C1]] : tensor<2x3xf32> to tensor<?x3xf32>
    // CHECK-NEXT: return %[[C2]] : tensor<?x3xf32>
    func.func @negative_middle_tightening(%x: tensor<?x3xf32>) -> tensor<?x3xf32> {
        %tight = tensor.cast %x : tensor<?x3xf32> to tensor<2x3xf32>
        %back = tensor.cast %tight : tensor<2x3xf32> to tensor<?x3xf32>
        return %back : tensor<?x3xf32>
    }

    // 反例 3：单次转换，输入不是另一个 tensor.cast
    // CHECK-LABEL: func.func @negative_single_cast(
    // CHECK-SAME: %[[ARG:.*]]: tensor<2x3xf32>) -> tensor<*xf32>
    // CHECK-NEXT: %[[C1:.*]] = tensor.cast %[[ARG]] : tensor<2x3xf32> to tensor<*xf32>
    // CHECK-NEXT: return %[[C1]] : tensor<*xf32>
    func.func @negative_single_cast(%x: tensor<2x3xf32>) -> tensor<*xf32> {
        %erased = tensor.cast %x : tensor<2x3xf32> to tensor<*xf32>
        return %erased : tensor<*xf32>
    }

    func.func private @printMemrefF32(tensor<*xf32>) attributes {llvm.emit_c_interface}
}