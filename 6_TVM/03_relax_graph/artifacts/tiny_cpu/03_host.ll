; ModuleID = 'TVMMod'
source_filename = "TVMMod"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-conda-linux-gnu"

%0 = type { i32, i32, double }
%1 = type { ptr, %2, i32, %3, ptr, ptr, i64 }
%2 = type { i32, i32 }
%3 = type { i8, i8, i16 }

@.str = private constant [10 x i8] c"TypeError\00", align 1
@.str.1 = private constant [10 x i8] c"Expected \00", align 1
@.str.2 = private constant [2 x i8] c"3\00", align 1
@.str.3 = private constant [11 x i8] c" arguments\00", align 1
@.str.4 = private constant [19 x i8] c" when calling:\0A  `\00", align 1
@.str.5 = private constant [136 x i8] c"add(a1: Tensor([T.int64(2), T.int64(3)], float32), b1: Tensor([T.int64(3)], float32), T_add: Tensor([T.int64(2), T.int64(3)], float32))\00", align 1
@.str.6 = private constant [2 x i8] c"`\00", align 1
@.str.7 = private constant [21 x i8] c"args pointer is NULL\00", align 1
@.str.8 = private constant [30 x i8] c"Mismatched type on argument #\00", align 1
@.str.9 = private constant [2 x i8] c"0\00", align 1
@.str.10 = private constant [15 x i8] c"`,\0A  expected \00", align 1
@.str.11 = private constant [7 x i8] c"Tensor\00", align 1
@.str.12 = private constant [2 x i8] c"1\00", align 1
@.str.13 = private constant [2 x i8] c"2\00", align 1
@.str.14 = private constant [11 x i8] c"ValueError\00", align 1
@.str.15 = private constant [12 x i8] c"Mismatched \00", align 1
@.str.16 = private constant [3 x i8] c"a1\00", align 1
@.str.17 = private constant [20 x i8] c".ndim on argument #\00", align 1
@.str.18 = private constant [21 x i8] c".dtype on argument #\00", align 1
@.str.19 = private constant [8 x i8] c"float32\00", align 1
@.str.20 = private constant [27 x i8] c".device_type on argument #\00", align 1
@.str.21 = private constant [4 x i8] c"cpu\00", align 1
@.str.22 = private constant [3 x i8] c"b1\00", align 1
@.str.23 = private constant [6 x i8] c"T_add\00", align 1
@.str.24 = private constant [23 x i8] c".strides on argument #\00", align 1
@.str.25 = private constant [34 x i8] c"`,\0A  expected to be compact array\00", align 1
@.str.26 = private constant [36 x i8] c" data pointer is NULL on argument #\00", align 1
@.str.27 = private constant [36 x i8] c"`,\0A  expected non-NULL data pointer\00", align 1
@.str.28 = private constant [13 x i8] c"b1.device_id\00", align 1
@.str.29 = private constant [15 x i8] c" on argument #\00", align 1
@.str.30 = private constant [24 x i8] c"`,\0A  expected to match \00", align 1
@.str.31 = private constant [13 x i8] c"a1.device_id\00", align 1
@.str.32 = private constant [16 x i8] c"T_add.device_id\00", align 1
@.str.33 = private constant [9 x i8] c"Invalid \00", align 1
@.str.34 = private constant [12 x i8] c"a1.shape[0]\00", align 1
@.str.35 = private constant [12 x i8] c"a1.shape[1]\00", align 1
@.str.36 = private constant [15 x i8] c"a1.byte_offset\00", align 1
@.str.37 = private constant [12 x i8] c"b1.shape[0]\00", align 1
@.str.38 = private constant [15 x i8] c"b1.byte_offset\00", align 1
@.str.39 = private constant [15 x i8] c"T_add.shape[0]\00", align 1
@.str.40 = private constant [15 x i8] c"T_add.shape[1]\00", align 1
@.str.41 = private constant [18 x i8] c"T_add.byte_offset\00", align 1
@.str.42 = private constant [137 x i8] c"add1(a2: Tensor([T.int64(2), T.int64(2)], float32), b2: Tensor([T.int64(2)], float32), T_add: Tensor([T.int64(2), T.int64(2)], float32))\00", align 1
@.str.43 = private constant [3 x i8] c"a2\00", align 1
@.str.44 = private constant [3 x i8] c"b2\00", align 1
@.str.45 = private constant [13 x i8] c"b2.device_id\00", align 1
@.str.46 = private constant [13 x i8] c"a2.device_id\00", align 1
@.str.47 = private constant [12 x i8] c"a2.shape[0]\00", align 1
@.str.48 = private constant [12 x i8] c"a2.shape[1]\00", align 1
@.str.49 = private constant [15 x i8] c"a2.byte_offset\00", align 1
@.str.50 = private constant [12 x i8] c"b2.shape[0]\00", align 1
@.str.51 = private constant [15 x i8] c"b2.byte_offset\00", align 1
@.str.52 = private constant [151 x i8] c"matmul(x: Tensor([T.int64(2), T.int64(2)], float32), w1: Tensor([T.int64(2), T.int64(3)], float32), matmul: Tensor([T.int64(2), T.int64(3)], float32))\00", align 1
@.str.53 = private constant [2 x i8] c"x\00", align 1
@.str.54 = private constant [3 x i8] c"w1\00", align 1
@.str.55 = private constant [7 x i8] c"matmul\00", align 1
@.str.56 = private constant [13 x i8] c"w1.device_id\00", align 1
@.str.57 = private constant [12 x i8] c"x.device_id\00", align 1
@.str.58 = private constant [17 x i8] c"matmul.device_id\00", align 1
@.str.59 = private constant [11 x i8] c"x.shape[0]\00", align 1
@.str.60 = private constant [11 x i8] c"x.shape[1]\00", align 1
@.str.61 = private constant [14 x i8] c"x.byte_offset\00", align 1
@.str.62 = private constant [12 x i8] c"w1.shape[0]\00", align 1
@.str.63 = private constant [12 x i8] c"w1.shape[1]\00", align 1
@.str.64 = private constant [15 x i8] c"w1.byte_offset\00", align 1
@.str.65 = private constant [16 x i8] c"matmul.shape[0]\00", align 1
@.str.66 = private constant [16 x i8] c"matmul.shape[1]\00", align 1
@.str.67 = private constant [19 x i8] c"matmul.byte_offset\00", align 1
@.str.68 = private constant [152 x i8] c"matmul1(h: Tensor([T.int64(2), T.int64(3)], float32), w2: Tensor([T.int64(3), T.int64(2)], float32), matmul: Tensor([T.int64(2), T.int64(2)], float32))\00", align 1
@.str.69 = private constant [2 x i8] c"h\00", align 1
@.str.70 = private constant [3 x i8] c"w2\00", align 1
@.str.71 = private constant [13 x i8] c"w2.device_id\00", align 1
@.str.72 = private constant [12 x i8] c"h.device_id\00", align 1
@.str.73 = private constant [11 x i8] c"h.shape[0]\00", align 1
@.str.74 = private constant [11 x i8] c"h.shape[1]\00", align 1
@.str.75 = private constant [14 x i8] c"h.byte_offset\00", align 1
@.str.76 = private constant [12 x i8] c"w2.shape[0]\00", align 1
@.str.77 = private constant [12 x i8] c"w2.shape[1]\00", align 1
@.str.78 = private constant [15 x i8] c"w2.byte_offset\00", align 1
@.str.79 = private constant [104 x i8] c"relu(z1: Tensor([T.int64(2), T.int64(3)], float32), compute: Tensor([T.int64(2), T.int64(3)], float32))\00", align 1
@.str.80 = private constant [3 x i8] c"z1\00", align 1
@.str.81 = private constant [8 x i8] c"compute\00", align 1
@.str.82 = private constant [18 x i8] c"compute.device_id\00", align 1
@.str.83 = private constant [13 x i8] c"z1.device_id\00", align 1
@.str.84 = private constant [12 x i8] c"z1.shape[0]\00", align 1
@.str.85 = private constant [12 x i8] c"z1.shape[1]\00", align 1
@.str.86 = private constant [15 x i8] c"z1.byte_offset\00", align 1
@.str.87 = private constant [17 x i8] c"compute.shape[0]\00", align 1
@.str.88 = private constant [17 x i8] c"compute.shape[1]\00", align 1
@.str.89 = private constant [20 x i8] c"compute.byte_offset\00", align 1
@llvm.global_ctors = appending global [0 x { i32, ptr, ptr }] zeroinitializer

define dllexport noundef i32 @__tvm_ffi_add(ptr noalias nocapture readnone %self_handle, ptr noalias readonly %args, i32 %num_args, ptr noalias nocapture readnone %result) local_unnamed_addr #0 !dbg !5 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %self_handle, metadata !11, metadata !DIExpression()), !dbg !15
  tail call void @llvm.dbg.value(metadata ptr %args, metadata !12, metadata !DIExpression()), !dbg !15
  tail call void @llvm.dbg.value(metadata i32 %num_args, metadata !13, metadata !DIExpression()), !dbg !15
  tail call void @llvm.dbg.value(metadata ptr %result, metadata !14, metadata !DIExpression()), !dbg !15
  %0 = icmp eq i32 %num_args, 3, !dbg !15
  br i1 %0, label %assert_end, label %assert_fail, !dbg !15, !prof !16

common.ret:                                       ; preds = %assert_end76, %assert_fail75, %assert_fail73, %assert_fail71, %assert_fail69, %assert_fail67, %assert_fail65, %assert_fail63, %assert_fail61, %assert_fail59, %assert_fail57, %assert_fail55, %assert_fail51, %assert_fail49, %assert_fail47, %assert_fail43, %assert_fail41, %assert_fail37, %assert_fail35, %assert_fail33, %assert_fail31, %assert_fail29, %assert_fail27, %assert_fail25, %assert_fail23, %assert_fail21, %assert_fail19, %assert_fail17, %assert_fail15, %assert_fail10, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail10 ], [ -1, %assert_fail15 ], [ -1, %assert_fail17 ], [ -1, %assert_fail19 ], [ -1, %assert_fail21 ], [ -1, %assert_fail23 ], [ -1, %assert_fail25 ], [ -1, %assert_fail27 ], [ -1, %assert_fail29 ], [ -1, %assert_fail31 ], [ -1, %assert_fail33 ], [ -1, %assert_fail35 ], [ -1, %assert_fail37 ], [ -1, %assert_fail41 ], [ -1, %assert_fail43 ], [ -1, %assert_fail47 ], [ -1, %assert_fail49 ], [ -1, %assert_fail51 ], [ -1, %assert_fail55 ], [ -1, %assert_fail57 ], [ -1, %assert_fail59 ], [ -1, %assert_fail61 ], [ -1, %assert_fail63 ], [ -1, %assert_fail65 ], [ -1, %assert_fail67 ], [ -1, %assert_fail69 ], [ -1, %assert_fail71 ], [ -1, %assert_fail73 ], [ -1, %assert_fail75 ], [ 0, %assert_end76 ]
  ret i32 %common.ret.op, !dbg !15

assert_fail:                                      ; preds = %entry
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.1, ptr nonnull @.str.2, ptr nonnull @.str.3, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.6), !dbg !15
  br label %common.ret

assert_end:                                       ; preds = %entry
  %.not = icmp eq ptr %args, null, !dbg !15
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !15, !prof !17

assert_fail1:                                     ; preds = %assert_end
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 4, ptr nonnull @.str.7, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.6, ptr null, ptr null), !dbg !15
  br label %common.ret

assert_end2:                                      ; preds = %assert_end
  %a1.type_index = load i32, ptr %args, align 4, !dbg !15
  call void @llvm.dbg.value(metadata i32 %a1.type_index, metadata !18, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.value(metadata i32 %a1.type_index, metadata !18, metadata !DIExpression()), !dbg !15
  %a1.type_index.fr = freeze i32 %a1.type_index, !dbg !15
  %1 = icmp sgt i32 %a1.type_index.fr, 63, !dbg !15
  br i1 %1, label %assert_end4, label %switch.early.test, !dbg !15

switch.early.test:                                ; preds = %assert_end2
  switch i32 %a1.type_index.fr, label %assert_fail3 [
    i32 0, label %if_else
    i32 4, label %if_else
    i32 7, label %if_else
  ], !dbg !15

assert_fail3:                                     ; preds = %switch.early.test
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret

assert_end4:                                      ; preds = %assert_end2
  %2 = icmp eq i32 %a1.type_index.fr, 70, !dbg !15
  br i1 %2, label %if_then, label %if_else, !dbg !15

if_then:                                          ; preds = %assert_end4
  %3 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !15
  %4 = load ptr, ptr %3, align 8, !dbg !15
  %5 = getelementptr inbounds i8, ptr %4, i64 24, !dbg !15
  br label %if_end, !dbg !15

if_else:                                          ; preds = %switch.early.test, %switch.early.test, %switch.early.test, %assert_end4
  %6 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !15
  %7 = load ptr, ptr %6, align 8, !dbg !15
  br label %if_end, !dbg !15

if_end:                                           ; preds = %if_else, %if_then
  %a1.handle = phi ptr [ %5, %if_then ], [ %7, %if_else ], !dbg !15
  call void @llvm.dbg.declare(metadata ptr %a1.handle, metadata !19, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %a1.handle, metadata !19, metadata !DIExpression()), !dbg !15
  %8 = getelementptr inbounds %0, ptr %args, i64 1, i32 0, !dbg !15
  %b1.type_index = load i32, ptr %8, align 4, !dbg !15
  call void @llvm.dbg.value(metadata i32 %b1.type_index, metadata !20, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.value(metadata i32 %b1.type_index, metadata !20, metadata !DIExpression()), !dbg !15
  %b1.type_index.fr = freeze i32 %b1.type_index, !dbg !15
  %9 = icmp sgt i32 %b1.type_index.fr, 63, !dbg !15
  br i1 %9, label %assert_end6, label %switch.early.test77, !dbg !15

switch.early.test77:                              ; preds = %if_end
  switch i32 %b1.type_index.fr, label %assert_fail5 [
    i32 0, label %if_else8
    i32 4, label %if_else8
    i32 7, label %if_else8
  ], !dbg !15

assert_fail5:                                     ; preds = %switch.early.test77
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret

assert_end6:                                      ; preds = %if_end
  %10 = icmp eq i32 %b1.type_index.fr, 70, !dbg !15
  br i1 %10, label %if_then7, label %if_else8, !dbg !15

if_then7:                                         ; preds = %assert_end6
  %11 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !15
  %12 = load ptr, ptr %11, align 8, !dbg !15
  %13 = getelementptr inbounds i8, ptr %12, i64 24, !dbg !15
  br label %if_end9, !dbg !15

if_else8:                                         ; preds = %switch.early.test77, %switch.early.test77, %switch.early.test77, %assert_end6
  %14 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !15
  %15 = load ptr, ptr %14, align 8, !dbg !15
  br label %if_end9, !dbg !15

if_end9:                                          ; preds = %if_else8, %if_then7
  %b1.handle = phi ptr [ %13, %if_then7 ], [ %15, %if_else8 ], !dbg !15
  call void @llvm.dbg.declare(metadata ptr %b1.handle, metadata !21, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %b1.handle, metadata !21, metadata !DIExpression()), !dbg !15
  %16 = getelementptr inbounds %0, ptr %args, i64 2, i32 0, !dbg !15
  %T_add.type_index = load i32, ptr %16, align 4, !dbg !15
  call void @llvm.dbg.value(metadata i32 %T_add.type_index, metadata !22, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.value(metadata i32 %T_add.type_index, metadata !22, metadata !DIExpression()), !dbg !15
  %T_add.type_index.fr = freeze i32 %T_add.type_index, !dbg !15
  %17 = icmp sgt i32 %T_add.type_index.fr, 63, !dbg !15
  br i1 %17, label %assert_end11, label %switch.early.test78, !dbg !15

switch.early.test78:                              ; preds = %if_end9
  switch i32 %T_add.type_index.fr, label %assert_fail10 [
    i32 0, label %if_else13
    i32 4, label %if_else13
    i32 7, label %if_else13
  ], !dbg !15

assert_fail10:                                    ; preds = %switch.early.test78
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret

assert_end11:                                     ; preds = %if_end9
  %18 = icmp eq i32 %T_add.type_index.fr, 70, !dbg !15
  br i1 %18, label %if_then12, label %if_else13, !dbg !15

if_then12:                                        ; preds = %assert_end11
  %19 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !15
  %20 = load ptr, ptr %19, align 8, !dbg !15
  %21 = getelementptr inbounds i8, ptr %20, i64 24, !dbg !15
  br label %if_end14, !dbg !15

if_else13:                                        ; preds = %switch.early.test78, %switch.early.test78, %switch.early.test78, %assert_end11
  %22 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !15
  %23 = load ptr, ptr %22, align 8, !dbg !15
  br label %if_end14, !dbg !15

if_end14:                                         ; preds = %if_else13, %if_then12
  %T_add.handle = phi ptr [ %21, %if_then12 ], [ %23, %if_else13 ], !dbg !15
  call void @llvm.dbg.declare(metadata ptr %T_add.handle, metadata !23, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %T_add.handle, metadata !23, metadata !DIExpression()), !dbg !15
  %.not79 = icmp eq ptr %a1.handle, null, !dbg !15
  br i1 %.not79, label %assert_fail15, label %assert_end16, !dbg !15, !prof !17

assert_fail15:                                    ; preds = %if_end14
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret

assert_end16:                                     ; preds = %if_end14
  %24 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 2, !dbg !15
  %25 = load i32, ptr %24, align 4, !dbg !15
  %26 = icmp eq i32 %25, 2, !dbg !15
  br i1 %26, label %assert_end18, label %assert_fail17, !dbg !15, !prof !16

assert_fail17:                                    ; preds = %assert_end16
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.16, ptr nonnull @.str.17, ptr nonnull @.str.9, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !15
  br label %common.ret

assert_end18:                                     ; preds = %assert_end16
  %27 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 3, i32 2, !dbg !15
  %28 = load i16, ptr %27, align 2, !dbg !15
  %29 = icmp eq i16 %28, 1, !dbg !15
  %30 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 3, i32 1, !dbg !15
  %31 = load i8, ptr %30, align 1, !dbg !15
  %32 = icmp eq i8 %31, 32, !dbg !15
  %33 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 3, i32 0, !dbg !15
  %34 = load i8, ptr %33, align 1, !dbg !15
  %35 = icmp eq i8 %34, 2, !dbg !15
  %36 = and i1 %32, %35, !dbg !15
  %37 = and i1 %29, %36, !dbg !15
  br i1 %37, label %assert_end20, label %assert_fail19, !dbg !15, !prof !16

assert_fail19:                                    ; preds = %assert_end18
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.16, ptr nonnull @.str.18, ptr nonnull @.str.9, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !15
  br label %common.ret

assert_end20:                                     ; preds = %assert_end18
  %38 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 4, !dbg !15
  %add.a1_shape = load ptr, ptr %38, align 8, !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.a1_shape, metadata !24, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.a1_shape, metadata !24, metadata !DIExpression()), !dbg !15
  %39 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 5, !dbg !15
  %add.a1_strides = load ptr, ptr %39, align 8, !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.a1_strides, metadata !27, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.a1_strides, metadata !27, metadata !DIExpression()), !dbg !15
  %40 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 1, i32 0, !dbg !15
  %41 = load i32, ptr %40, align 4, !dbg !15
  %42 = icmp eq i32 %41, 1, !dbg !15
  br i1 %42, label %assert_end22, label %assert_fail21, !dbg !15, !prof !16

assert_fail21:                                    ; preds = %assert_end20
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.16, ptr nonnull @.str.20, ptr nonnull @.str.9, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !15
  br label %common.ret

assert_end22:                                     ; preds = %assert_end20
  %43 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 1, i32 1, !dbg !15
  %dev_id = load i32, ptr %43, align 4, !dbg !15
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !28, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !28, metadata !DIExpression()), !dbg !15
  %.not80 = icmp eq ptr %b1.handle, null, !dbg !15
  br i1 %.not80, label %assert_fail23, label %assert_end24, !dbg !15, !prof !17

assert_fail23:                                    ; preds = %assert_end22
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret

assert_end24:                                     ; preds = %assert_end22
  %44 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 2, !dbg !15
  %45 = load i32, ptr %44, align 4, !dbg !15
  %46 = icmp eq i32 %45, 1, !dbg !15
  br i1 %46, label %assert_end26, label %assert_fail25, !dbg !15, !prof !16

assert_fail25:                                    ; preds = %assert_end24
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.22, ptr nonnull @.str.17, ptr nonnull @.str.12, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.12), !dbg !15
  br label %common.ret

assert_end26:                                     ; preds = %assert_end24
  %47 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 3, i32 2, !dbg !15
  %48 = load i16, ptr %47, align 2, !dbg !15
  %49 = icmp eq i16 %48, 1, !dbg !15
  %50 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 3, i32 1, !dbg !15
  %51 = load i8, ptr %50, align 1, !dbg !15
  %52 = icmp eq i8 %51, 32, !dbg !15
  %53 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 3, i32 0, !dbg !15
  %54 = load i8, ptr %53, align 1, !dbg !15
  %55 = icmp eq i8 %54, 2, !dbg !15
  %56 = and i1 %52, %55, !dbg !15
  %57 = and i1 %49, %56, !dbg !15
  br i1 %57, label %assert_end28, label %assert_fail27, !dbg !15, !prof !16

assert_fail27:                                    ; preds = %assert_end26
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.22, ptr nonnull @.str.18, ptr nonnull @.str.12, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !15
  br label %common.ret

assert_end28:                                     ; preds = %assert_end26
  %58 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 4, !dbg !15
  %add.b1_shape = load ptr, ptr %58, align 8, !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.b1_shape, metadata !29, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.b1_shape, metadata !29, metadata !DIExpression()), !dbg !15
  %59 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 5, !dbg !15
  %add.b1_strides = load ptr, ptr %59, align 8, !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.b1_strides, metadata !30, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.b1_strides, metadata !30, metadata !DIExpression()), !dbg !15
  %60 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 1, i32 0, !dbg !15
  %61 = load i32, ptr %60, align 4, !dbg !15
  %62 = icmp eq i32 %61, 1, !dbg !15
  br i1 %62, label %assert_end30, label %assert_fail29, !dbg !15, !prof !16

assert_fail29:                                    ; preds = %assert_end28
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.22, ptr nonnull @.str.20, ptr nonnull @.str.12, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !15
  br label %common.ret

assert_end30:                                     ; preds = %assert_end28
  %.not81 = icmp eq ptr %T_add.handle, null, !dbg !15
  br i1 %.not81, label %assert_fail31, label %assert_end32, !dbg !15, !prof !17

assert_fail31:                                    ; preds = %assert_end30
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret

assert_end32:                                     ; preds = %assert_end30
  %63 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 2, !dbg !15
  %64 = load i32, ptr %63, align 4, !dbg !15
  %65 = icmp eq i32 %64, 2, !dbg !15
  br i1 %65, label %assert_end34, label %assert_fail33, !dbg !15, !prof !16

assert_fail33:                                    ; preds = %assert_end32
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.17, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !15
  br label %common.ret

assert_end34:                                     ; preds = %assert_end32
  %66 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 3, i32 2, !dbg !15
  %67 = load i16, ptr %66, align 2, !dbg !15
  %68 = icmp eq i16 %67, 1, !dbg !15
  %69 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 3, i32 1, !dbg !15
  %70 = load i8, ptr %69, align 1, !dbg !15
  %71 = icmp eq i8 %70, 32, !dbg !15
  %72 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 3, i32 0, !dbg !15
  %73 = load i8, ptr %72, align 1, !dbg !15
  %74 = icmp eq i8 %73, 2, !dbg !15
  %75 = and i1 %71, %74, !dbg !15
  %76 = and i1 %68, %75, !dbg !15
  br i1 %76, label %assert_end36, label %assert_fail35, !dbg !15, !prof !16

assert_fail35:                                    ; preds = %assert_end34
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.18, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !15
  br label %common.ret

assert_end36:                                     ; preds = %assert_end34
  %77 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 4, !dbg !15
  %add.T_add_shape = load ptr, ptr %77, align 8, !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.T_add_shape, metadata !31, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.T_add_shape, metadata !31, metadata !DIExpression()), !dbg !15
  %78 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 5, !dbg !15
  %add.T_add_strides = load ptr, ptr %78, align 8, !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.T_add_strides, metadata !32, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.T_add_strides, metadata !32, metadata !DIExpression()), !dbg !15
  %79 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 1, i32 0, !dbg !15
  %80 = load i32, ptr %79, align 4, !dbg !15
  %81 = icmp eq i32 %80, 1, !dbg !15
  br i1 %81, label %assert_end38, label %assert_fail37, !dbg !15, !prof !16

assert_fail37:                                    ; preds = %assert_end36
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.20, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !15
  br label %common.ret

assert_end38:                                     ; preds = %assert_end36
  %.not82 = icmp eq ptr %add.a1_strides, null, !dbg !15
  br i1 %.not82, label %if_end40, label %if_then39, !dbg !15, !prof !17

if_then39:                                        ; preds = %assert_end38
  %82 = load i64, ptr %add.a1_strides, align 8, !dbg !15
  %83 = icmp eq i64 %82, 3, !dbg !15
  %84 = getelementptr inbounds i64, ptr %add.a1_strides, i64 1, !dbg !15
  %85 = load i64, ptr %84, align 8, !dbg !15
  %86 = icmp eq i64 %85, 1, !dbg !15
  %87 = and i1 %83, %86, !dbg !15
  br i1 %87, label %if_end40, label %assert_fail41, !dbg !15, !prof !16

if_end40:                                         ; preds = %if_then39, %assert_end38
  %88 = load ptr, ptr %a1.handle, align 8, !dbg !15
  %.not83 = icmp eq ptr %88, null, !dbg !15
  br i1 %.not83, label %assert_fail43, label %assert_end44, !dbg !15, !prof !17

assert_fail41:                                    ; preds = %if_then39
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.16, ptr nonnull @.str.24, ptr nonnull @.str.9, ptr nonnull @.str.5, ptr nonnull @.str.25, ptr null), !dbg !15
  br label %common.ret

assert_fail43:                                    ; preds = %if_end40
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.16, ptr nonnull @.str.26, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.27), !dbg !15
  br label %common.ret

assert_end44:                                     ; preds = %if_end40
  %.not84 = icmp eq ptr %add.b1_strides, null, !dbg !15
  br i1 %.not84, label %if_end46, label %if_then45, !dbg !15, !prof !17

if_then45:                                        ; preds = %assert_end44
  %89 = load i64, ptr %add.b1_strides, align 8, !dbg !15
  %90 = icmp eq i64 %89, 1, !dbg !15
  br i1 %90, label %if_end46, label %assert_fail47, !dbg !15, !prof !16

if_end46:                                         ; preds = %if_then45, %assert_end44
  %91 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 1, i32 1, !dbg !15
  %92 = load i32, ptr %91, align 4, !dbg !15
  %93 = icmp eq i32 %dev_id, %92, !dbg !15
  br i1 %93, label %assert_end50, label %assert_fail49, !dbg !15, !prof !16

assert_fail47:                                    ; preds = %if_then45
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.22, ptr nonnull @.str.24, ptr nonnull @.str.12, ptr nonnull @.str.5, ptr nonnull @.str.25, ptr null), !dbg !15
  br label %common.ret

assert_fail49:                                    ; preds = %if_end46
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.28, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.5, ptr nonnull @.str.30, ptr nonnull @.str.31), !dbg !15
  br label %common.ret

assert_end50:                                     ; preds = %if_end46
  %94 = load ptr, ptr %b1.handle, align 8, !dbg !15
  %.not85 = icmp eq ptr %94, null, !dbg !15
  br i1 %.not85, label %assert_fail51, label %assert_end52, !dbg !15, !prof !17

assert_fail51:                                    ; preds = %assert_end50
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.22, ptr nonnull @.str.26, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.27), !dbg !15
  br label %common.ret

assert_end52:                                     ; preds = %assert_end50
  %.not86 = icmp eq ptr %add.T_add_strides, null, !dbg !15
  br i1 %.not86, label %if_end54, label %if_then53, !dbg !15, !prof !17

if_then53:                                        ; preds = %assert_end52
  %95 = load i64, ptr %add.T_add_strides, align 8, !dbg !15
  %96 = icmp eq i64 %95, 3, !dbg !15
  %97 = getelementptr inbounds i64, ptr %add.T_add_strides, i64 1, !dbg !15
  %98 = load i64, ptr %97, align 8, !dbg !15
  %99 = icmp eq i64 %98, 1, !dbg !15
  %100 = and i1 %96, %99, !dbg !15
  br i1 %100, label %if_end54, label %assert_fail55, !dbg !15, !prof !16

if_end54:                                         ; preds = %if_then53, %assert_end52
  %101 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 1, i32 1, !dbg !15
  %102 = load i32, ptr %101, align 4, !dbg !15
  %103 = icmp eq i32 %dev_id, %102, !dbg !15
  br i1 %103, label %assert_end58, label %assert_fail57, !dbg !15, !prof !16

assert_fail55:                                    ; preds = %if_then53
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.24, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.25, ptr null), !dbg !15
  br label %common.ret

assert_fail57:                                    ; preds = %if_end54
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.32, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.30, ptr nonnull @.str.31), !dbg !15
  br label %common.ret

assert_end58:                                     ; preds = %if_end54
  %104 = load ptr, ptr %T_add.handle, align 8, !dbg !15
  %.not87 = icmp eq ptr %104, null, !dbg !15
  br i1 %.not87, label %assert_fail59, label %assert_end60, !dbg !15, !prof !17

assert_fail59:                                    ; preds = %assert_end58
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.23, ptr nonnull @.str.26, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.27), !dbg !15
  br label %common.ret

assert_end60:                                     ; preds = %assert_end58
  %105 = load i64, ptr %add.a1_shape, align 8, !dbg !15
  %106 = icmp eq i64 %105, 2, !dbg !15
  br i1 %106, label %assert_end62, label %assert_fail61, !dbg !15, !prof !16

assert_fail61:                                    ; preds = %assert_end60
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.34, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !15
  br label %common.ret

assert_end62:                                     ; preds = %assert_end60
  %107 = getelementptr inbounds i64, ptr %add.a1_shape, i64 1, !dbg !15
  %108 = load i64, ptr %107, align 8, !dbg !15
  %109 = icmp eq i64 %108, 3, !dbg !15
  br i1 %109, label %assert_end64, label %assert_fail63, !dbg !15, !prof !16

assert_fail63:                                    ; preds = %assert_end62
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.35, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.2), !dbg !15
  br label %common.ret

assert_end64:                                     ; preds = %assert_end62
  %110 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 6, !dbg !15
  %111 = load i64, ptr %110, align 8, !dbg !15
  %112 = icmp eq i64 %111, 0, !dbg !15
  br i1 %112, label %assert_end66, label %assert_fail65, !dbg !15, !prof !16

assert_fail65:                                    ; preds = %assert_end64
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.36, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !15
  br label %common.ret

assert_end66:                                     ; preds = %assert_end64
  %113 = load i64, ptr %add.b1_shape, align 8, !dbg !15
  %114 = icmp eq i64 %113, 3, !dbg !15
  br i1 %114, label %assert_end68, label %assert_fail67, !dbg !15, !prof !16

assert_fail67:                                    ; preds = %assert_end66
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.37, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.2), !dbg !15
  br label %common.ret

assert_end68:                                     ; preds = %assert_end66
  %115 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 6, !dbg !15
  %116 = load i64, ptr %115, align 8, !dbg !15
  %117 = icmp eq i64 %116, 0, !dbg !15
  br i1 %117, label %assert_end70, label %assert_fail69, !dbg !15, !prof !16

assert_fail69:                                    ; preds = %assert_end68
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.38, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !15
  br label %common.ret

assert_end70:                                     ; preds = %assert_end68
  %118 = load i64, ptr %add.T_add_shape, align 8, !dbg !15
  %119 = icmp eq i64 %118, 2, !dbg !15
  br i1 %119, label %assert_end72, label %assert_fail71, !dbg !15, !prof !16

assert_fail71:                                    ; preds = %assert_end70
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.39, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !15
  br label %common.ret

assert_end72:                                     ; preds = %assert_end70
  %120 = getelementptr inbounds i64, ptr %add.T_add_shape, i64 1, !dbg !15
  %121 = load i64, ptr %120, align 8, !dbg !15
  %122 = icmp eq i64 %121, 3, !dbg !15
  br i1 %122, label %assert_end74, label %assert_fail73, !dbg !15, !prof !16

assert_fail73:                                    ; preds = %assert_end72
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.40, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.2), !dbg !15
  br label %common.ret

assert_end74:                                     ; preds = %assert_end72
  %123 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 6, !dbg !15
  %124 = load i64, ptr %123, align 8, !dbg !15
  %125 = icmp eq i64 %124, 0, !dbg !15
  br i1 %125, label %assert_end76, label %assert_fail75, !dbg !15, !prof !16

assert_fail75:                                    ; preds = %assert_end74
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.41, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !15
  br label %common.ret

assert_end76:                                     ; preds = %assert_end74
  call void @llvm.dbg.declare(metadata ptr %88, metadata !33, metadata !DIExpression()), !dbg !15
  call void @llvm.assume(i1 true) [ "align"(ptr %88, i64 64) ], !dbg !15
  call void @llvm.dbg.declare(metadata ptr %94, metadata !36, metadata !DIExpression()), !dbg !15
  call void @llvm.assume(i1 true) [ "align"(ptr %94, i64 64) ], !dbg !15
  call void @llvm.dbg.declare(metadata ptr %104, metadata !37, metadata !DIExpression()), !dbg !15
  call void @llvm.assume(i1 true) [ "align"(ptr %104, i64 64) ], !dbg !15
  tail call fastcc void @add_compute_(ptr nonnull %88, ptr nonnull %94, ptr nonnull %104), !dbg !15
  br label %common.ret
}

define dllexport noundef i32 @__tvm_ffi_add1(ptr noalias nocapture readnone %self_handle, ptr noalias readonly %args, i32 %num_args, ptr noalias nocapture readnone %result) local_unnamed_addr #0 !dbg !38 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %self_handle, metadata !40, metadata !DIExpression()), !dbg !44
  tail call void @llvm.dbg.value(metadata ptr %args, metadata !41, metadata !DIExpression()), !dbg !44
  tail call void @llvm.dbg.value(metadata i32 %num_args, metadata !42, metadata !DIExpression()), !dbg !44
  tail call void @llvm.dbg.value(metadata ptr %result, metadata !43, metadata !DIExpression()), !dbg !44
  %0 = icmp eq i32 %num_args, 3, !dbg !44
  br i1 %0, label %assert_end, label %assert_fail, !dbg !44, !prof !16

common.ret:                                       ; preds = %assert_end76, %assert_fail75, %assert_fail73, %assert_fail71, %assert_fail69, %assert_fail67, %assert_fail65, %assert_fail63, %assert_fail61, %assert_fail59, %assert_fail57, %assert_fail55, %assert_fail51, %assert_fail49, %assert_fail47, %assert_fail43, %assert_fail41, %assert_fail37, %assert_fail35, %assert_fail33, %assert_fail31, %assert_fail29, %assert_fail27, %assert_fail25, %assert_fail23, %assert_fail21, %assert_fail19, %assert_fail17, %assert_fail15, %assert_fail10, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail10 ], [ -1, %assert_fail15 ], [ -1, %assert_fail17 ], [ -1, %assert_fail19 ], [ -1, %assert_fail21 ], [ -1, %assert_fail23 ], [ -1, %assert_fail25 ], [ -1, %assert_fail27 ], [ -1, %assert_fail29 ], [ -1, %assert_fail31 ], [ -1, %assert_fail33 ], [ -1, %assert_fail35 ], [ -1, %assert_fail37 ], [ -1, %assert_fail41 ], [ -1, %assert_fail43 ], [ -1, %assert_fail47 ], [ -1, %assert_fail49 ], [ -1, %assert_fail51 ], [ -1, %assert_fail55 ], [ -1, %assert_fail57 ], [ -1, %assert_fail59 ], [ -1, %assert_fail61 ], [ -1, %assert_fail63 ], [ -1, %assert_fail65 ], [ -1, %assert_fail67 ], [ -1, %assert_fail69 ], [ -1, %assert_fail71 ], [ -1, %assert_fail73 ], [ -1, %assert_fail75 ], [ 0, %assert_end76 ]
  ret i32 %common.ret.op, !dbg !44

assert_fail:                                      ; preds = %entry
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.1, ptr nonnull @.str.2, ptr nonnull @.str.3, ptr nonnull @.str.4, ptr nonnull @.str.42, ptr nonnull @.str.6), !dbg !44
  br label %common.ret

assert_end:                                       ; preds = %entry
  %.not = icmp eq ptr %args, null, !dbg !44
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !44, !prof !17

assert_fail1:                                     ; preds = %assert_end
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 4, ptr nonnull @.str.7, ptr nonnull @.str.4, ptr nonnull @.str.42, ptr nonnull @.str.6, ptr null, ptr null), !dbg !44
  br label %common.ret

assert_end2:                                      ; preds = %assert_end
  %a2.type_index = load i32, ptr %args, align 4, !dbg !44
  call void @llvm.dbg.value(metadata i32 %a2.type_index, metadata !45, metadata !DIExpression()), !dbg !44
  call void @llvm.dbg.value(metadata i32 %a2.type_index, metadata !45, metadata !DIExpression()), !dbg !44
  %a2.type_index.fr = freeze i32 %a2.type_index, !dbg !44
  %1 = icmp sgt i32 %a2.type_index.fr, 63, !dbg !44
  br i1 %1, label %assert_end4, label %switch.early.test, !dbg !44

switch.early.test:                                ; preds = %assert_end2
  switch i32 %a2.type_index.fr, label %assert_fail3 [
    i32 0, label %if_else
    i32 4, label %if_else
    i32 7, label %if_else
  ], !dbg !44

assert_fail3:                                     ; preds = %switch.early.test
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !44
  br label %common.ret

assert_end4:                                      ; preds = %assert_end2
  %2 = icmp eq i32 %a2.type_index.fr, 70, !dbg !44
  br i1 %2, label %if_then, label %if_else, !dbg !44

if_then:                                          ; preds = %assert_end4
  %3 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !44
  %4 = load ptr, ptr %3, align 8, !dbg !44
  %5 = getelementptr inbounds i8, ptr %4, i64 24, !dbg !44
  br label %if_end, !dbg !44

if_else:                                          ; preds = %switch.early.test, %switch.early.test, %switch.early.test, %assert_end4
  %6 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !44
  %7 = load ptr, ptr %6, align 8, !dbg !44
  br label %if_end, !dbg !44

if_end:                                           ; preds = %if_else, %if_then
  %a2.handle = phi ptr [ %5, %if_then ], [ %7, %if_else ], !dbg !44
  call void @llvm.dbg.declare(metadata ptr %a2.handle, metadata !46, metadata !DIExpression()), !dbg !44
  call void @llvm.dbg.declare(metadata ptr %a2.handle, metadata !46, metadata !DIExpression()), !dbg !44
  %8 = getelementptr inbounds %0, ptr %args, i64 1, i32 0, !dbg !44
  %b2.type_index = load i32, ptr %8, align 4, !dbg !44
  call void @llvm.dbg.value(metadata i32 %b2.type_index, metadata !47, metadata !DIExpression()), !dbg !44
  call void @llvm.dbg.value(metadata i32 %b2.type_index, metadata !47, metadata !DIExpression()), !dbg !44
  %b2.type_index.fr = freeze i32 %b2.type_index, !dbg !44
  %9 = icmp sgt i32 %b2.type_index.fr, 63, !dbg !44
  br i1 %9, label %assert_end6, label %switch.early.test77, !dbg !44

switch.early.test77:                              ; preds = %if_end
  switch i32 %b2.type_index.fr, label %assert_fail5 [
    i32 0, label %if_else8
    i32 4, label %if_else8
    i32 7, label %if_else8
  ], !dbg !44

assert_fail5:                                     ; preds = %switch.early.test77
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !44
  br label %common.ret

assert_end6:                                      ; preds = %if_end
  %10 = icmp eq i32 %b2.type_index.fr, 70, !dbg !44
  br i1 %10, label %if_then7, label %if_else8, !dbg !44

if_then7:                                         ; preds = %assert_end6
  %11 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !44
  %12 = load ptr, ptr %11, align 8, !dbg !44
  %13 = getelementptr inbounds i8, ptr %12, i64 24, !dbg !44
  br label %if_end9, !dbg !44

if_else8:                                         ; preds = %switch.early.test77, %switch.early.test77, %switch.early.test77, %assert_end6
  %14 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !44
  %15 = load ptr, ptr %14, align 8, !dbg !44
  br label %if_end9, !dbg !44

if_end9:                                          ; preds = %if_else8, %if_then7
  %b2.handle = phi ptr [ %13, %if_then7 ], [ %15, %if_else8 ], !dbg !44
  call void @llvm.dbg.declare(metadata ptr %b2.handle, metadata !48, metadata !DIExpression()), !dbg !44
  call void @llvm.dbg.declare(metadata ptr %b2.handle, metadata !48, metadata !DIExpression()), !dbg !44
  %16 = getelementptr inbounds %0, ptr %args, i64 2, i32 0, !dbg !44
  %T_add.type_index = load i32, ptr %16, align 4, !dbg !44
  call void @llvm.dbg.value(metadata i32 %T_add.type_index, metadata !49, metadata !DIExpression()), !dbg !44
  call void @llvm.dbg.value(metadata i32 %T_add.type_index, metadata !49, metadata !DIExpression()), !dbg !44
  %T_add.type_index.fr = freeze i32 %T_add.type_index, !dbg !44
  %17 = icmp sgt i32 %T_add.type_index.fr, 63, !dbg !44
  br i1 %17, label %assert_end11, label %switch.early.test78, !dbg !44

switch.early.test78:                              ; preds = %if_end9
  switch i32 %T_add.type_index.fr, label %assert_fail10 [
    i32 0, label %if_else13
    i32 4, label %if_else13
    i32 7, label %if_else13
  ], !dbg !44

assert_fail10:                                    ; preds = %switch.early.test78
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !44
  br label %common.ret

assert_end11:                                     ; preds = %if_end9
  %18 = icmp eq i32 %T_add.type_index.fr, 70, !dbg !44
  br i1 %18, label %if_then12, label %if_else13, !dbg !44

if_then12:                                        ; preds = %assert_end11
  %19 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !44
  %20 = load ptr, ptr %19, align 8, !dbg !44
  %21 = getelementptr inbounds i8, ptr %20, i64 24, !dbg !44
  br label %if_end14, !dbg !44

if_else13:                                        ; preds = %switch.early.test78, %switch.early.test78, %switch.early.test78, %assert_end11
  %22 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !44
  %23 = load ptr, ptr %22, align 8, !dbg !44
  br label %if_end14, !dbg !44

if_end14:                                         ; preds = %if_else13, %if_then12
  %T_add.handle = phi ptr [ %21, %if_then12 ], [ %23, %if_else13 ], !dbg !44
  call void @llvm.dbg.declare(metadata ptr %T_add.handle, metadata !50, metadata !DIExpression()), !dbg !44
  call void @llvm.dbg.declare(metadata ptr %T_add.handle, metadata !50, metadata !DIExpression()), !dbg !44
  %.not79 = icmp eq ptr %a2.handle, null, !dbg !44
  br i1 %.not79, label %assert_fail15, label %assert_end16, !dbg !44, !prof !17

assert_fail15:                                    ; preds = %if_end14
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !44
  br label %common.ret

assert_end16:                                     ; preds = %if_end14
  %24 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 2, !dbg !44
  %25 = load i32, ptr %24, align 4, !dbg !44
  %26 = icmp eq i32 %25, 2, !dbg !44
  br i1 %26, label %assert_end18, label %assert_fail17, !dbg !44, !prof !16

assert_fail17:                                    ; preds = %assert_end16
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.43, ptr nonnull @.str.17, ptr nonnull @.str.9, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !44
  br label %common.ret

assert_end18:                                     ; preds = %assert_end16
  %27 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 3, i32 2, !dbg !44
  %28 = load i16, ptr %27, align 2, !dbg !44
  %29 = icmp eq i16 %28, 1, !dbg !44
  %30 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 3, i32 1, !dbg !44
  %31 = load i8, ptr %30, align 1, !dbg !44
  %32 = icmp eq i8 %31, 32, !dbg !44
  %33 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 3, i32 0, !dbg !44
  %34 = load i8, ptr %33, align 1, !dbg !44
  %35 = icmp eq i8 %34, 2, !dbg !44
  %36 = and i1 %32, %35, !dbg !44
  %37 = and i1 %29, %36, !dbg !44
  br i1 %37, label %assert_end20, label %assert_fail19, !dbg !44, !prof !16

assert_fail19:                                    ; preds = %assert_end18
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.43, ptr nonnull @.str.18, ptr nonnull @.str.9, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !44
  br label %common.ret

assert_end20:                                     ; preds = %assert_end18
  %38 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 4, !dbg !44
  %add1.a2_shape = load ptr, ptr %38, align 8, !dbg !44
  call void @llvm.dbg.declare(metadata ptr %add1.a2_shape, metadata !51, metadata !DIExpression()), !dbg !44
  call void @llvm.dbg.declare(metadata ptr %add1.a2_shape, metadata !51, metadata !DIExpression()), !dbg !44
  %39 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 5, !dbg !44
  %add1.a2_strides = load ptr, ptr %39, align 8, !dbg !44
  call void @llvm.dbg.declare(metadata ptr %add1.a2_strides, metadata !52, metadata !DIExpression()), !dbg !44
  call void @llvm.dbg.declare(metadata ptr %add1.a2_strides, metadata !52, metadata !DIExpression()), !dbg !44
  %40 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 1, i32 0, !dbg !44
  %41 = load i32, ptr %40, align 4, !dbg !44
  %42 = icmp eq i32 %41, 1, !dbg !44
  br i1 %42, label %assert_end22, label %assert_fail21, !dbg !44, !prof !16

assert_fail21:                                    ; preds = %assert_end20
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.43, ptr nonnull @.str.20, ptr nonnull @.str.9, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !44
  br label %common.ret

assert_end22:                                     ; preds = %assert_end20
  %43 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 1, i32 1, !dbg !44
  %dev_id = load i32, ptr %43, align 4, !dbg !44
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !53, metadata !DIExpression()), !dbg !44
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !53, metadata !DIExpression()), !dbg !44
  %.not80 = icmp eq ptr %b2.handle, null, !dbg !44
  br i1 %.not80, label %assert_fail23, label %assert_end24, !dbg !44, !prof !17

assert_fail23:                                    ; preds = %assert_end22
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !44
  br label %common.ret

assert_end24:                                     ; preds = %assert_end22
  %44 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 2, !dbg !44
  %45 = load i32, ptr %44, align 4, !dbg !44
  %46 = icmp eq i32 %45, 1, !dbg !44
  br i1 %46, label %assert_end26, label %assert_fail25, !dbg !44, !prof !16

assert_fail25:                                    ; preds = %assert_end24
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.44, ptr nonnull @.str.17, ptr nonnull @.str.12, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.12), !dbg !44
  br label %common.ret

assert_end26:                                     ; preds = %assert_end24
  %47 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 3, i32 2, !dbg !44
  %48 = load i16, ptr %47, align 2, !dbg !44
  %49 = icmp eq i16 %48, 1, !dbg !44
  %50 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 3, i32 1, !dbg !44
  %51 = load i8, ptr %50, align 1, !dbg !44
  %52 = icmp eq i8 %51, 32, !dbg !44
  %53 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 3, i32 0, !dbg !44
  %54 = load i8, ptr %53, align 1, !dbg !44
  %55 = icmp eq i8 %54, 2, !dbg !44
  %56 = and i1 %52, %55, !dbg !44
  %57 = and i1 %49, %56, !dbg !44
  br i1 %57, label %assert_end28, label %assert_fail27, !dbg !44, !prof !16

assert_fail27:                                    ; preds = %assert_end26
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.44, ptr nonnull @.str.18, ptr nonnull @.str.12, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !44
  br label %common.ret

assert_end28:                                     ; preds = %assert_end26
  %58 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 4, !dbg !44
  %add1.b2_shape = load ptr, ptr %58, align 8, !dbg !44
  call void @llvm.dbg.declare(metadata ptr %add1.b2_shape, metadata !54, metadata !DIExpression()), !dbg !44
  call void @llvm.dbg.declare(metadata ptr %add1.b2_shape, metadata !54, metadata !DIExpression()), !dbg !44
  %59 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 5, !dbg !44
  %add1.b2_strides = load ptr, ptr %59, align 8, !dbg !44
  call void @llvm.dbg.declare(metadata ptr %add1.b2_strides, metadata !55, metadata !DIExpression()), !dbg !44
  call void @llvm.dbg.declare(metadata ptr %add1.b2_strides, metadata !55, metadata !DIExpression()), !dbg !44
  %60 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 1, i32 0, !dbg !44
  %61 = load i32, ptr %60, align 4, !dbg !44
  %62 = icmp eq i32 %61, 1, !dbg !44
  br i1 %62, label %assert_end30, label %assert_fail29, !dbg !44, !prof !16

assert_fail29:                                    ; preds = %assert_end28
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.44, ptr nonnull @.str.20, ptr nonnull @.str.12, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !44
  br label %common.ret

assert_end30:                                     ; preds = %assert_end28
  %.not81 = icmp eq ptr %T_add.handle, null, !dbg !44
  br i1 %.not81, label %assert_fail31, label %assert_end32, !dbg !44, !prof !17

assert_fail31:                                    ; preds = %assert_end30
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !44
  br label %common.ret

assert_end32:                                     ; preds = %assert_end30
  %63 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 2, !dbg !44
  %64 = load i32, ptr %63, align 4, !dbg !44
  %65 = icmp eq i32 %64, 2, !dbg !44
  br i1 %65, label %assert_end34, label %assert_fail33, !dbg !44, !prof !16

assert_fail33:                                    ; preds = %assert_end32
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.17, ptr nonnull @.str.13, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !44
  br label %common.ret

assert_end34:                                     ; preds = %assert_end32
  %66 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 3, i32 2, !dbg !44
  %67 = load i16, ptr %66, align 2, !dbg !44
  %68 = icmp eq i16 %67, 1, !dbg !44
  %69 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 3, i32 1, !dbg !44
  %70 = load i8, ptr %69, align 1, !dbg !44
  %71 = icmp eq i8 %70, 32, !dbg !44
  %72 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 3, i32 0, !dbg !44
  %73 = load i8, ptr %72, align 1, !dbg !44
  %74 = icmp eq i8 %73, 2, !dbg !44
  %75 = and i1 %71, %74, !dbg !44
  %76 = and i1 %68, %75, !dbg !44
  br i1 %76, label %assert_end36, label %assert_fail35, !dbg !44, !prof !16

assert_fail35:                                    ; preds = %assert_end34
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.18, ptr nonnull @.str.13, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !44
  br label %common.ret

assert_end36:                                     ; preds = %assert_end34
  %77 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 4, !dbg !44
  %add1.T_add_shape = load ptr, ptr %77, align 8, !dbg !44
  call void @llvm.dbg.declare(metadata ptr %add1.T_add_shape, metadata !56, metadata !DIExpression()), !dbg !44
  call void @llvm.dbg.declare(metadata ptr %add1.T_add_shape, metadata !56, metadata !DIExpression()), !dbg !44
  %78 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 5, !dbg !44
  %add1.T_add_strides = load ptr, ptr %78, align 8, !dbg !44
  call void @llvm.dbg.declare(metadata ptr %add1.T_add_strides, metadata !57, metadata !DIExpression()), !dbg !44
  call void @llvm.dbg.declare(metadata ptr %add1.T_add_strides, metadata !57, metadata !DIExpression()), !dbg !44
  %79 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 1, i32 0, !dbg !44
  %80 = load i32, ptr %79, align 4, !dbg !44
  %81 = icmp eq i32 %80, 1, !dbg !44
  br i1 %81, label %assert_end38, label %assert_fail37, !dbg !44, !prof !16

assert_fail37:                                    ; preds = %assert_end36
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.20, ptr nonnull @.str.13, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !44
  br label %common.ret

assert_end38:                                     ; preds = %assert_end36
  %.not82 = icmp eq ptr %add1.a2_strides, null, !dbg !44
  br i1 %.not82, label %if_end40, label %if_then39, !dbg !44, !prof !17

if_then39:                                        ; preds = %assert_end38
  %82 = load i64, ptr %add1.a2_strides, align 8, !dbg !44
  %83 = icmp eq i64 %82, 2, !dbg !44
  %84 = getelementptr inbounds i64, ptr %add1.a2_strides, i64 1, !dbg !44
  %85 = load i64, ptr %84, align 8, !dbg !44
  %86 = icmp eq i64 %85, 1, !dbg !44
  %87 = and i1 %83, %86, !dbg !44
  br i1 %87, label %if_end40, label %assert_fail41, !dbg !44, !prof !16

if_end40:                                         ; preds = %if_then39, %assert_end38
  %88 = load ptr, ptr %a2.handle, align 8, !dbg !44
  %.not83 = icmp eq ptr %88, null, !dbg !44
  br i1 %.not83, label %assert_fail43, label %assert_end44, !dbg !44, !prof !17

assert_fail41:                                    ; preds = %if_then39
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.43, ptr nonnull @.str.24, ptr nonnull @.str.9, ptr nonnull @.str.42, ptr nonnull @.str.25, ptr null), !dbg !44
  br label %common.ret

assert_fail43:                                    ; preds = %if_end40
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.43, ptr nonnull @.str.26, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.42, ptr nonnull @.str.27), !dbg !44
  br label %common.ret

assert_end44:                                     ; preds = %if_end40
  %.not84 = icmp eq ptr %add1.b2_strides, null, !dbg !44
  br i1 %.not84, label %if_end46, label %if_then45, !dbg !44, !prof !17

if_then45:                                        ; preds = %assert_end44
  %89 = load i64, ptr %add1.b2_strides, align 8, !dbg !44
  %90 = icmp eq i64 %89, 1, !dbg !44
  br i1 %90, label %if_end46, label %assert_fail47, !dbg !44, !prof !16

if_end46:                                         ; preds = %if_then45, %assert_end44
  %91 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 1, i32 1, !dbg !44
  %92 = load i32, ptr %91, align 4, !dbg !44
  %93 = icmp eq i32 %dev_id, %92, !dbg !44
  br i1 %93, label %assert_end50, label %assert_fail49, !dbg !44, !prof !16

assert_fail47:                                    ; preds = %if_then45
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.44, ptr nonnull @.str.24, ptr nonnull @.str.12, ptr nonnull @.str.42, ptr nonnull @.str.25, ptr null), !dbg !44
  br label %common.ret

assert_fail49:                                    ; preds = %if_end46
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.45, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.42, ptr nonnull @.str.30, ptr nonnull @.str.46), !dbg !44
  br label %common.ret

assert_end50:                                     ; preds = %if_end46
  %94 = load ptr, ptr %b2.handle, align 8, !dbg !44
  %.not85 = icmp eq ptr %94, null, !dbg !44
  br i1 %.not85, label %assert_fail51, label %assert_end52, !dbg !44, !prof !17

assert_fail51:                                    ; preds = %assert_end50
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.44, ptr nonnull @.str.26, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.42, ptr nonnull @.str.27), !dbg !44
  br label %common.ret

assert_end52:                                     ; preds = %assert_end50
  %.not86 = icmp eq ptr %add1.T_add_strides, null, !dbg !44
  br i1 %.not86, label %if_end54, label %if_then53, !dbg !44, !prof !17

if_then53:                                        ; preds = %assert_end52
  %95 = load i64, ptr %add1.T_add_strides, align 8, !dbg !44
  %96 = icmp eq i64 %95, 2, !dbg !44
  %97 = getelementptr inbounds i64, ptr %add1.T_add_strides, i64 1, !dbg !44
  %98 = load i64, ptr %97, align 8, !dbg !44
  %99 = icmp eq i64 %98, 1, !dbg !44
  %100 = and i1 %96, %99, !dbg !44
  br i1 %100, label %if_end54, label %assert_fail55, !dbg !44, !prof !16

if_end54:                                         ; preds = %if_then53, %assert_end52
  %101 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 1, i32 1, !dbg !44
  %102 = load i32, ptr %101, align 4, !dbg !44
  %103 = icmp eq i32 %dev_id, %102, !dbg !44
  br i1 %103, label %assert_end58, label %assert_fail57, !dbg !44, !prof !16

assert_fail55:                                    ; preds = %if_then53
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.24, ptr nonnull @.str.13, ptr nonnull @.str.42, ptr nonnull @.str.25, ptr null), !dbg !44
  br label %common.ret

assert_fail57:                                    ; preds = %if_end54
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.32, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.42, ptr nonnull @.str.30, ptr nonnull @.str.46), !dbg !44
  br label %common.ret

assert_end58:                                     ; preds = %if_end54
  %104 = load ptr, ptr %T_add.handle, align 8, !dbg !44
  %.not87 = icmp eq ptr %104, null, !dbg !44
  br i1 %.not87, label %assert_fail59, label %assert_end60, !dbg !44, !prof !17

assert_fail59:                                    ; preds = %assert_end58
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.23, ptr nonnull @.str.26, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.42, ptr nonnull @.str.27), !dbg !44
  br label %common.ret

assert_end60:                                     ; preds = %assert_end58
  %105 = load i64, ptr %add1.a2_shape, align 8, !dbg !44
  %106 = icmp eq i64 %105, 2, !dbg !44
  br i1 %106, label %assert_end62, label %assert_fail61, !dbg !44, !prof !16

assert_fail61:                                    ; preds = %assert_end60
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.47, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !44
  br label %common.ret

assert_end62:                                     ; preds = %assert_end60
  %107 = getelementptr inbounds i64, ptr %add1.a2_shape, i64 1, !dbg !44
  %108 = load i64, ptr %107, align 8, !dbg !44
  %109 = icmp eq i64 %108, 2, !dbg !44
  br i1 %109, label %assert_end64, label %assert_fail63, !dbg !44, !prof !16

assert_fail63:                                    ; preds = %assert_end62
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.48, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !44
  br label %common.ret

assert_end64:                                     ; preds = %assert_end62
  %110 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 6, !dbg !44
  %111 = load i64, ptr %110, align 8, !dbg !44
  %112 = icmp eq i64 %111, 0, !dbg !44
  br i1 %112, label %assert_end66, label %assert_fail65, !dbg !44, !prof !16

assert_fail65:                                    ; preds = %assert_end64
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.49, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !44
  br label %common.ret

assert_end66:                                     ; preds = %assert_end64
  %113 = load i64, ptr %add1.b2_shape, align 8, !dbg !44
  %114 = icmp eq i64 %113, 2, !dbg !44
  br i1 %114, label %assert_end68, label %assert_fail67, !dbg !44, !prof !16

assert_fail67:                                    ; preds = %assert_end66
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.50, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !44
  br label %common.ret

assert_end68:                                     ; preds = %assert_end66
  %115 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 6, !dbg !44
  %116 = load i64, ptr %115, align 8, !dbg !44
  %117 = icmp eq i64 %116, 0, !dbg !44
  br i1 %117, label %assert_end70, label %assert_fail69, !dbg !44, !prof !16

assert_fail69:                                    ; preds = %assert_end68
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.51, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !44
  br label %common.ret

assert_end70:                                     ; preds = %assert_end68
  %118 = load i64, ptr %add1.T_add_shape, align 8, !dbg !44
  %119 = icmp eq i64 %118, 2, !dbg !44
  br i1 %119, label %assert_end72, label %assert_fail71, !dbg !44, !prof !16

assert_fail71:                                    ; preds = %assert_end70
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.39, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !44
  br label %common.ret

assert_end72:                                     ; preds = %assert_end70
  %120 = getelementptr inbounds i64, ptr %add1.T_add_shape, i64 1, !dbg !44
  %121 = load i64, ptr %120, align 8, !dbg !44
  %122 = icmp eq i64 %121, 2, !dbg !44
  br i1 %122, label %assert_end74, label %assert_fail73, !dbg !44, !prof !16

assert_fail73:                                    ; preds = %assert_end72
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.40, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !44
  br label %common.ret

assert_end74:                                     ; preds = %assert_end72
  %123 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 6, !dbg !44
  %124 = load i64, ptr %123, align 8, !dbg !44
  %125 = icmp eq i64 %124, 0, !dbg !44
  br i1 %125, label %assert_end76, label %assert_fail75, !dbg !44, !prof !16

assert_fail75:                                    ; preds = %assert_end74
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.41, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.42, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !44
  br label %common.ret

assert_end76:                                     ; preds = %assert_end74
  call void @llvm.dbg.declare(metadata ptr %88, metadata !58, metadata !DIExpression()), !dbg !44
  call void @llvm.assume(i1 true) [ "align"(ptr %88, i64 64) ], !dbg !44
  call void @llvm.dbg.declare(metadata ptr %94, metadata !59, metadata !DIExpression()), !dbg !44
  call void @llvm.assume(i1 true) [ "align"(ptr %94, i64 64) ], !dbg !44
  call void @llvm.dbg.declare(metadata ptr %104, metadata !60, metadata !DIExpression()), !dbg !44
  call void @llvm.assume(i1 true) [ "align"(ptr %104, i64 64) ], !dbg !44
  tail call fastcc void @add1_compute_(ptr nonnull %88, ptr nonnull %94, ptr nonnull %104), !dbg !44
  br label %common.ret
}

define dllexport noundef i32 @__tvm_ffi_matmul(ptr noalias nocapture readnone %self_handle, ptr noalias readonly %args, i32 %num_args, ptr noalias nocapture readnone %result) local_unnamed_addr #0 !dbg !61 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %self_handle, metadata !63, metadata !DIExpression()), !dbg !67
  tail call void @llvm.dbg.value(metadata ptr %args, metadata !64, metadata !DIExpression()), !dbg !67
  tail call void @llvm.dbg.value(metadata i32 %num_args, metadata !65, metadata !DIExpression()), !dbg !67
  tail call void @llvm.dbg.value(metadata ptr %result, metadata !66, metadata !DIExpression()), !dbg !67
  %0 = icmp eq i32 %num_args, 3, !dbg !67
  br i1 %0, label %assert_end, label %assert_fail, !dbg !67, !prof !16

common.ret:                                       ; preds = %assert_end78, %assert_fail77, %assert_fail75, %assert_fail73, %assert_fail71, %assert_fail69, %assert_fail67, %assert_fail65, %assert_fail63, %assert_fail61, %assert_fail59, %assert_fail57, %assert_fail55, %assert_fail51, %assert_fail49, %assert_fail47, %assert_fail43, %assert_fail41, %assert_fail37, %assert_fail35, %assert_fail33, %assert_fail31, %assert_fail29, %assert_fail27, %assert_fail25, %assert_fail23, %assert_fail21, %assert_fail19, %assert_fail17, %assert_fail15, %assert_fail10, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail10 ], [ -1, %assert_fail15 ], [ -1, %assert_fail17 ], [ -1, %assert_fail19 ], [ -1, %assert_fail21 ], [ -1, %assert_fail23 ], [ -1, %assert_fail25 ], [ -1, %assert_fail27 ], [ -1, %assert_fail29 ], [ -1, %assert_fail31 ], [ -1, %assert_fail33 ], [ -1, %assert_fail35 ], [ -1, %assert_fail37 ], [ -1, %assert_fail41 ], [ -1, %assert_fail43 ], [ -1, %assert_fail47 ], [ -1, %assert_fail49 ], [ -1, %assert_fail51 ], [ -1, %assert_fail55 ], [ -1, %assert_fail57 ], [ -1, %assert_fail59 ], [ -1, %assert_fail61 ], [ -1, %assert_fail63 ], [ -1, %assert_fail65 ], [ -1, %assert_fail67 ], [ -1, %assert_fail69 ], [ -1, %assert_fail71 ], [ -1, %assert_fail73 ], [ -1, %assert_fail75 ], [ -1, %assert_fail77 ], [ 0, %assert_end78 ]
  ret i32 %common.ret.op, !dbg !67

assert_fail:                                      ; preds = %entry
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.1, ptr nonnull @.str.2, ptr nonnull @.str.3, ptr nonnull @.str.4, ptr nonnull @.str.52, ptr nonnull @.str.6), !dbg !67
  br label %common.ret

assert_end:                                       ; preds = %entry
  %.not = icmp eq ptr %args, null, !dbg !67
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !67, !prof !17

assert_fail1:                                     ; preds = %assert_end
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 4, ptr nonnull @.str.7, ptr nonnull @.str.4, ptr nonnull @.str.52, ptr nonnull @.str.6, ptr null, ptr null), !dbg !67
  br label %common.ret

assert_end2:                                      ; preds = %assert_end
  %x.type_index = load i32, ptr %args, align 4, !dbg !67
  call void @llvm.dbg.value(metadata i32 %x.type_index, metadata !68, metadata !DIExpression()), !dbg !67
  call void @llvm.dbg.value(metadata i32 %x.type_index, metadata !68, metadata !DIExpression()), !dbg !67
  %x.type_index.fr = freeze i32 %x.type_index, !dbg !67
  %1 = icmp sgt i32 %x.type_index.fr, 63, !dbg !67
  br i1 %1, label %assert_end4, label %switch.early.test, !dbg !67

switch.early.test:                                ; preds = %assert_end2
  switch i32 %x.type_index.fr, label %assert_fail3 [
    i32 0, label %if_else
    i32 4, label %if_else
    i32 7, label %if_else
  ], !dbg !67

assert_fail3:                                     ; preds = %switch.early.test
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !67
  br label %common.ret

assert_end4:                                      ; preds = %assert_end2
  %2 = icmp eq i32 %x.type_index.fr, 70, !dbg !67
  br i1 %2, label %if_then, label %if_else, !dbg !67

if_then:                                          ; preds = %assert_end4
  %3 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !67
  %4 = load ptr, ptr %3, align 8, !dbg !67
  %5 = getelementptr inbounds i8, ptr %4, i64 24, !dbg !67
  br label %if_end, !dbg !67

if_else:                                          ; preds = %switch.early.test, %switch.early.test, %switch.early.test, %assert_end4
  %6 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !67
  %7 = load ptr, ptr %6, align 8, !dbg !67
  br label %if_end, !dbg !67

if_end:                                           ; preds = %if_else, %if_then
  %x.handle = phi ptr [ %5, %if_then ], [ %7, %if_else ], !dbg !67
  call void @llvm.dbg.declare(metadata ptr %x.handle, metadata !69, metadata !DIExpression()), !dbg !67
  call void @llvm.dbg.declare(metadata ptr %x.handle, metadata !69, metadata !DIExpression()), !dbg !67
  %8 = getelementptr inbounds %0, ptr %args, i64 1, i32 0, !dbg !67
  %w1.type_index = load i32, ptr %8, align 4, !dbg !67
  call void @llvm.dbg.value(metadata i32 %w1.type_index, metadata !70, metadata !DIExpression()), !dbg !67
  call void @llvm.dbg.value(metadata i32 %w1.type_index, metadata !70, metadata !DIExpression()), !dbg !67
  %w1.type_index.fr = freeze i32 %w1.type_index, !dbg !67
  %9 = icmp sgt i32 %w1.type_index.fr, 63, !dbg !67
  br i1 %9, label %assert_end6, label %switch.early.test79, !dbg !67

switch.early.test79:                              ; preds = %if_end
  switch i32 %w1.type_index.fr, label %assert_fail5 [
    i32 0, label %if_else8
    i32 4, label %if_else8
    i32 7, label %if_else8
  ], !dbg !67

assert_fail5:                                     ; preds = %switch.early.test79
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !67
  br label %common.ret

assert_end6:                                      ; preds = %if_end
  %10 = icmp eq i32 %w1.type_index.fr, 70, !dbg !67
  br i1 %10, label %if_then7, label %if_else8, !dbg !67

if_then7:                                         ; preds = %assert_end6
  %11 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !67
  %12 = load ptr, ptr %11, align 8, !dbg !67
  %13 = getelementptr inbounds i8, ptr %12, i64 24, !dbg !67
  br label %if_end9, !dbg !67

if_else8:                                         ; preds = %switch.early.test79, %switch.early.test79, %switch.early.test79, %assert_end6
  %14 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !67
  %15 = load ptr, ptr %14, align 8, !dbg !67
  br label %if_end9, !dbg !67

if_end9:                                          ; preds = %if_else8, %if_then7
  %w1.handle = phi ptr [ %13, %if_then7 ], [ %15, %if_else8 ], !dbg !67
  call void @llvm.dbg.declare(metadata ptr %w1.handle, metadata !71, metadata !DIExpression()), !dbg !67
  call void @llvm.dbg.declare(metadata ptr %w1.handle, metadata !71, metadata !DIExpression()), !dbg !67
  %16 = getelementptr inbounds %0, ptr %args, i64 2, i32 0, !dbg !67
  %matmul.type_index = load i32, ptr %16, align 4, !dbg !67
  call void @llvm.dbg.value(metadata i32 %matmul.type_index, metadata !72, metadata !DIExpression()), !dbg !67
  call void @llvm.dbg.value(metadata i32 %matmul.type_index, metadata !72, metadata !DIExpression()), !dbg !67
  %matmul.type_index.fr = freeze i32 %matmul.type_index, !dbg !67
  %17 = icmp sgt i32 %matmul.type_index.fr, 63, !dbg !67
  br i1 %17, label %assert_end11, label %switch.early.test80, !dbg !67

switch.early.test80:                              ; preds = %if_end9
  switch i32 %matmul.type_index.fr, label %assert_fail10 [
    i32 0, label %if_else13
    i32 4, label %if_else13
    i32 7, label %if_else13
  ], !dbg !67

assert_fail10:                                    ; preds = %switch.early.test80
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !67
  br label %common.ret

assert_end11:                                     ; preds = %if_end9
  %18 = icmp eq i32 %matmul.type_index.fr, 70, !dbg !67
  br i1 %18, label %if_then12, label %if_else13, !dbg !67

if_then12:                                        ; preds = %assert_end11
  %19 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !67
  %20 = load ptr, ptr %19, align 8, !dbg !67
  %21 = getelementptr inbounds i8, ptr %20, i64 24, !dbg !67
  br label %if_end14, !dbg !67

if_else13:                                        ; preds = %switch.early.test80, %switch.early.test80, %switch.early.test80, %assert_end11
  %22 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !67
  %23 = load ptr, ptr %22, align 8, !dbg !67
  br label %if_end14, !dbg !67

if_end14:                                         ; preds = %if_else13, %if_then12
  %matmul.handle = phi ptr [ %21, %if_then12 ], [ %23, %if_else13 ], !dbg !67
  call void @llvm.dbg.declare(metadata ptr %matmul.handle, metadata !73, metadata !DIExpression()), !dbg !67
  call void @llvm.dbg.declare(metadata ptr %matmul.handle, metadata !73, metadata !DIExpression()), !dbg !67
  %.not81 = icmp eq ptr %x.handle, null, !dbg !67
  br i1 %.not81, label %assert_fail15, label %assert_end16, !dbg !67, !prof !17

assert_fail15:                                    ; preds = %if_end14
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !67
  br label %common.ret

assert_end16:                                     ; preds = %if_end14
  %24 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 2, !dbg !67
  %25 = load i32, ptr %24, align 4, !dbg !67
  %26 = icmp eq i32 %25, 2, !dbg !67
  br i1 %26, label %assert_end18, label %assert_fail17, !dbg !67, !prof !16

assert_fail17:                                    ; preds = %assert_end16
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.53, ptr nonnull @.str.17, ptr nonnull @.str.9, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !67
  br label %common.ret

assert_end18:                                     ; preds = %assert_end16
  %27 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 3, i32 2, !dbg !67
  %28 = load i16, ptr %27, align 2, !dbg !67
  %29 = icmp eq i16 %28, 1, !dbg !67
  %30 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 3, i32 1, !dbg !67
  %31 = load i8, ptr %30, align 1, !dbg !67
  %32 = icmp eq i8 %31, 32, !dbg !67
  %33 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 3, i32 0, !dbg !67
  %34 = load i8, ptr %33, align 1, !dbg !67
  %35 = icmp eq i8 %34, 2, !dbg !67
  %36 = and i1 %32, %35, !dbg !67
  %37 = and i1 %29, %36, !dbg !67
  br i1 %37, label %assert_end20, label %assert_fail19, !dbg !67, !prof !16

assert_fail19:                                    ; preds = %assert_end18
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.53, ptr nonnull @.str.18, ptr nonnull @.str.9, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !67
  br label %common.ret

assert_end20:                                     ; preds = %assert_end18
  %38 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 4, !dbg !67
  %matmul.x_shape = load ptr, ptr %38, align 8, !dbg !67
  call void @llvm.dbg.declare(metadata ptr %matmul.x_shape, metadata !74, metadata !DIExpression()), !dbg !67
  call void @llvm.dbg.declare(metadata ptr %matmul.x_shape, metadata !74, metadata !DIExpression()), !dbg !67
  %39 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 5, !dbg !67
  %matmul.x_strides = load ptr, ptr %39, align 8, !dbg !67
  call void @llvm.dbg.declare(metadata ptr %matmul.x_strides, metadata !75, metadata !DIExpression()), !dbg !67
  call void @llvm.dbg.declare(metadata ptr %matmul.x_strides, metadata !75, metadata !DIExpression()), !dbg !67
  %40 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 1, i32 0, !dbg !67
  %41 = load i32, ptr %40, align 4, !dbg !67
  %42 = icmp eq i32 %41, 1, !dbg !67
  br i1 %42, label %assert_end22, label %assert_fail21, !dbg !67, !prof !16

assert_fail21:                                    ; preds = %assert_end20
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.53, ptr nonnull @.str.20, ptr nonnull @.str.9, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !67
  br label %common.ret

assert_end22:                                     ; preds = %assert_end20
  %43 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 1, i32 1, !dbg !67
  %dev_id = load i32, ptr %43, align 4, !dbg !67
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !76, metadata !DIExpression()), !dbg !67
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !76, metadata !DIExpression()), !dbg !67
  %.not82 = icmp eq ptr %w1.handle, null, !dbg !67
  br i1 %.not82, label %assert_fail23, label %assert_end24, !dbg !67, !prof !17

assert_fail23:                                    ; preds = %assert_end22
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !67
  br label %common.ret

assert_end24:                                     ; preds = %assert_end22
  %44 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 2, !dbg !67
  %45 = load i32, ptr %44, align 4, !dbg !67
  %46 = icmp eq i32 %45, 2, !dbg !67
  br i1 %46, label %assert_end26, label %assert_fail25, !dbg !67, !prof !16

assert_fail25:                                    ; preds = %assert_end24
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.54, ptr nonnull @.str.17, ptr nonnull @.str.12, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !67
  br label %common.ret

assert_end26:                                     ; preds = %assert_end24
  %47 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 3, i32 2, !dbg !67
  %48 = load i16, ptr %47, align 2, !dbg !67
  %49 = icmp eq i16 %48, 1, !dbg !67
  %50 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 3, i32 1, !dbg !67
  %51 = load i8, ptr %50, align 1, !dbg !67
  %52 = icmp eq i8 %51, 32, !dbg !67
  %53 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 3, i32 0, !dbg !67
  %54 = load i8, ptr %53, align 1, !dbg !67
  %55 = icmp eq i8 %54, 2, !dbg !67
  %56 = and i1 %52, %55, !dbg !67
  %57 = and i1 %49, %56, !dbg !67
  br i1 %57, label %assert_end28, label %assert_fail27, !dbg !67, !prof !16

assert_fail27:                                    ; preds = %assert_end26
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.54, ptr nonnull @.str.18, ptr nonnull @.str.12, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !67
  br label %common.ret

assert_end28:                                     ; preds = %assert_end26
  %58 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 4, !dbg !67
  %matmul.w1_shape = load ptr, ptr %58, align 8, !dbg !67
  call void @llvm.dbg.declare(metadata ptr %matmul.w1_shape, metadata !77, metadata !DIExpression()), !dbg !67
  call void @llvm.dbg.declare(metadata ptr %matmul.w1_shape, metadata !77, metadata !DIExpression()), !dbg !67
  %59 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 5, !dbg !67
  %matmul.w1_strides = load ptr, ptr %59, align 8, !dbg !67
  call void @llvm.dbg.declare(metadata ptr %matmul.w1_strides, metadata !78, metadata !DIExpression()), !dbg !67
  call void @llvm.dbg.declare(metadata ptr %matmul.w1_strides, metadata !78, metadata !DIExpression()), !dbg !67
  %60 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 1, i32 0, !dbg !67
  %61 = load i32, ptr %60, align 4, !dbg !67
  %62 = icmp eq i32 %61, 1, !dbg !67
  br i1 %62, label %assert_end30, label %assert_fail29, !dbg !67, !prof !16

assert_fail29:                                    ; preds = %assert_end28
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.54, ptr nonnull @.str.20, ptr nonnull @.str.12, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !67
  br label %common.ret

assert_end30:                                     ; preds = %assert_end28
  %.not83 = icmp eq ptr %matmul.handle, null, !dbg !67
  br i1 %.not83, label %assert_fail31, label %assert_end32, !dbg !67, !prof !17

assert_fail31:                                    ; preds = %assert_end30
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !67
  br label %common.ret

assert_end32:                                     ; preds = %assert_end30
  %63 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 2, !dbg !67
  %64 = load i32, ptr %63, align 4, !dbg !67
  %65 = icmp eq i32 %64, 2, !dbg !67
  br i1 %65, label %assert_end34, label %assert_fail33, !dbg !67, !prof !16

assert_fail33:                                    ; preds = %assert_end32
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.55, ptr nonnull @.str.17, ptr nonnull @.str.13, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !67
  br label %common.ret

assert_end34:                                     ; preds = %assert_end32
  %66 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 3, i32 2, !dbg !67
  %67 = load i16, ptr %66, align 2, !dbg !67
  %68 = icmp eq i16 %67, 1, !dbg !67
  %69 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 3, i32 1, !dbg !67
  %70 = load i8, ptr %69, align 1, !dbg !67
  %71 = icmp eq i8 %70, 32, !dbg !67
  %72 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 3, i32 0, !dbg !67
  %73 = load i8, ptr %72, align 1, !dbg !67
  %74 = icmp eq i8 %73, 2, !dbg !67
  %75 = and i1 %71, %74, !dbg !67
  %76 = and i1 %68, %75, !dbg !67
  br i1 %76, label %assert_end36, label %assert_fail35, !dbg !67, !prof !16

assert_fail35:                                    ; preds = %assert_end34
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.55, ptr nonnull @.str.18, ptr nonnull @.str.13, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !67
  br label %common.ret

assert_end36:                                     ; preds = %assert_end34
  %77 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 4, !dbg !67
  %matmul.matmul_shape = load ptr, ptr %77, align 8, !dbg !67
  call void @llvm.dbg.declare(metadata ptr %matmul.matmul_shape, metadata !79, metadata !DIExpression()), !dbg !67
  call void @llvm.dbg.declare(metadata ptr %matmul.matmul_shape, metadata !79, metadata !DIExpression()), !dbg !67
  %78 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 5, !dbg !67
  %matmul.matmul_strides = load ptr, ptr %78, align 8, !dbg !67
  call void @llvm.dbg.declare(metadata ptr %matmul.matmul_strides, metadata !80, metadata !DIExpression()), !dbg !67
  call void @llvm.dbg.declare(metadata ptr %matmul.matmul_strides, metadata !80, metadata !DIExpression()), !dbg !67
  %79 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 1, i32 0, !dbg !67
  %80 = load i32, ptr %79, align 4, !dbg !67
  %81 = icmp eq i32 %80, 1, !dbg !67
  br i1 %81, label %assert_end38, label %assert_fail37, !dbg !67, !prof !16

assert_fail37:                                    ; preds = %assert_end36
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.55, ptr nonnull @.str.20, ptr nonnull @.str.13, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !67
  br label %common.ret

assert_end38:                                     ; preds = %assert_end36
  %.not84 = icmp eq ptr %matmul.x_strides, null, !dbg !67
  br i1 %.not84, label %if_end40, label %if_then39, !dbg !67, !prof !17

if_then39:                                        ; preds = %assert_end38
  %82 = load i64, ptr %matmul.x_strides, align 8, !dbg !67
  %83 = icmp eq i64 %82, 2, !dbg !67
  %84 = getelementptr inbounds i64, ptr %matmul.x_strides, i64 1, !dbg !67
  %85 = load i64, ptr %84, align 8, !dbg !67
  %86 = icmp eq i64 %85, 1, !dbg !67
  %87 = and i1 %83, %86, !dbg !67
  br i1 %87, label %if_end40, label %assert_fail41, !dbg !67, !prof !16

if_end40:                                         ; preds = %if_then39, %assert_end38
  %88 = load ptr, ptr %x.handle, align 8, !dbg !67
  %.not85 = icmp eq ptr %88, null, !dbg !67
  br i1 %.not85, label %assert_fail43, label %assert_end44, !dbg !67, !prof !17

assert_fail41:                                    ; preds = %if_then39
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.53, ptr nonnull @.str.24, ptr nonnull @.str.9, ptr nonnull @.str.52, ptr nonnull @.str.25, ptr null), !dbg !67
  br label %common.ret

assert_fail43:                                    ; preds = %if_end40
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.53, ptr nonnull @.str.26, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.52, ptr nonnull @.str.27), !dbg !67
  br label %common.ret

assert_end44:                                     ; preds = %if_end40
  %.not86 = icmp eq ptr %matmul.w1_strides, null, !dbg !67
  br i1 %.not86, label %if_end46, label %if_then45, !dbg !67, !prof !17

if_then45:                                        ; preds = %assert_end44
  %89 = load i64, ptr %matmul.w1_strides, align 8, !dbg !67
  %90 = icmp eq i64 %89, 3, !dbg !67
  %91 = getelementptr inbounds i64, ptr %matmul.w1_strides, i64 1, !dbg !67
  %92 = load i64, ptr %91, align 8, !dbg !67
  %93 = icmp eq i64 %92, 1, !dbg !67
  %94 = and i1 %90, %93, !dbg !67
  br i1 %94, label %if_end46, label %assert_fail47, !dbg !67, !prof !16

if_end46:                                         ; preds = %if_then45, %assert_end44
  %95 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 1, i32 1, !dbg !67
  %96 = load i32, ptr %95, align 4, !dbg !67
  %97 = icmp eq i32 %dev_id, %96, !dbg !67
  br i1 %97, label %assert_end50, label %assert_fail49, !dbg !67, !prof !16

assert_fail47:                                    ; preds = %if_then45
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.54, ptr nonnull @.str.24, ptr nonnull @.str.12, ptr nonnull @.str.52, ptr nonnull @.str.25, ptr null), !dbg !67
  br label %common.ret

assert_fail49:                                    ; preds = %if_end46
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.56, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.52, ptr nonnull @.str.30, ptr nonnull @.str.57), !dbg !67
  br label %common.ret

assert_end50:                                     ; preds = %if_end46
  %98 = load ptr, ptr %w1.handle, align 8, !dbg !67
  %.not87 = icmp eq ptr %98, null, !dbg !67
  br i1 %.not87, label %assert_fail51, label %assert_end52, !dbg !67, !prof !17

assert_fail51:                                    ; preds = %assert_end50
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.54, ptr nonnull @.str.26, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.52, ptr nonnull @.str.27), !dbg !67
  br label %common.ret

assert_end52:                                     ; preds = %assert_end50
  %.not88 = icmp eq ptr %matmul.matmul_strides, null, !dbg !67
  br i1 %.not88, label %if_end54, label %if_then53, !dbg !67, !prof !17

if_then53:                                        ; preds = %assert_end52
  %99 = load i64, ptr %matmul.matmul_strides, align 8, !dbg !67
  %100 = icmp eq i64 %99, 3, !dbg !67
  %101 = getelementptr inbounds i64, ptr %matmul.matmul_strides, i64 1, !dbg !67
  %102 = load i64, ptr %101, align 8, !dbg !67
  %103 = icmp eq i64 %102, 1, !dbg !67
  %104 = and i1 %100, %103, !dbg !67
  br i1 %104, label %if_end54, label %assert_fail55, !dbg !67, !prof !16

if_end54:                                         ; preds = %if_then53, %assert_end52
  %105 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 1, i32 1, !dbg !67
  %106 = load i32, ptr %105, align 4, !dbg !67
  %107 = icmp eq i32 %dev_id, %106, !dbg !67
  br i1 %107, label %assert_end58, label %assert_fail57, !dbg !67, !prof !16

assert_fail55:                                    ; preds = %if_then53
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.55, ptr nonnull @.str.24, ptr nonnull @.str.13, ptr nonnull @.str.52, ptr nonnull @.str.25, ptr null), !dbg !67
  br label %common.ret

assert_fail57:                                    ; preds = %if_end54
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.58, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.52, ptr nonnull @.str.30, ptr nonnull @.str.57), !dbg !67
  br label %common.ret

assert_end58:                                     ; preds = %if_end54
  %108 = load ptr, ptr %matmul.handle, align 8, !dbg !67
  %.not89 = icmp eq ptr %108, null, !dbg !67
  br i1 %.not89, label %assert_fail59, label %assert_end60, !dbg !67, !prof !17

assert_fail59:                                    ; preds = %assert_end58
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.55, ptr nonnull @.str.26, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.52, ptr nonnull @.str.27), !dbg !67
  br label %common.ret

assert_end60:                                     ; preds = %assert_end58
  %109 = load i64, ptr %matmul.x_shape, align 8, !dbg !67
  %110 = icmp eq i64 %109, 2, !dbg !67
  br i1 %110, label %assert_end62, label %assert_fail61, !dbg !67, !prof !16

assert_fail61:                                    ; preds = %assert_end60
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.59, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !67
  br label %common.ret

assert_end62:                                     ; preds = %assert_end60
  %111 = getelementptr inbounds i64, ptr %matmul.x_shape, i64 1, !dbg !67
  %112 = load i64, ptr %111, align 8, !dbg !67
  %113 = icmp eq i64 %112, 2, !dbg !67
  br i1 %113, label %assert_end64, label %assert_fail63, !dbg !67, !prof !16

assert_fail63:                                    ; preds = %assert_end62
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.60, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !67
  br label %common.ret

assert_end64:                                     ; preds = %assert_end62
  %114 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 6, !dbg !67
  %115 = load i64, ptr %114, align 8, !dbg !67
  %116 = icmp eq i64 %115, 0, !dbg !67
  br i1 %116, label %assert_end66, label %assert_fail65, !dbg !67, !prof !16

assert_fail65:                                    ; preds = %assert_end64
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.61, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !67
  br label %common.ret

assert_end66:                                     ; preds = %assert_end64
  %117 = load i64, ptr %matmul.w1_shape, align 8, !dbg !67
  %118 = icmp eq i64 %117, 2, !dbg !67
  br i1 %118, label %assert_end68, label %assert_fail67, !dbg !67, !prof !16

assert_fail67:                                    ; preds = %assert_end66
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.62, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !67
  br label %common.ret

assert_end68:                                     ; preds = %assert_end66
  %119 = getelementptr inbounds i64, ptr %matmul.w1_shape, i64 1, !dbg !67
  %120 = load i64, ptr %119, align 8, !dbg !67
  %121 = icmp eq i64 %120, 3, !dbg !67
  br i1 %121, label %assert_end70, label %assert_fail69, !dbg !67, !prof !16

assert_fail69:                                    ; preds = %assert_end68
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.63, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.2), !dbg !67
  br label %common.ret

assert_end70:                                     ; preds = %assert_end68
  %122 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 6, !dbg !67
  %123 = load i64, ptr %122, align 8, !dbg !67
  %124 = icmp eq i64 %123, 0, !dbg !67
  br i1 %124, label %assert_end72, label %assert_fail71, !dbg !67, !prof !16

assert_fail71:                                    ; preds = %assert_end70
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.64, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !67
  br label %common.ret

assert_end72:                                     ; preds = %assert_end70
  %125 = load i64, ptr %matmul.matmul_shape, align 8, !dbg !67
  %126 = icmp eq i64 %125, 2, !dbg !67
  br i1 %126, label %assert_end74, label %assert_fail73, !dbg !67, !prof !16

assert_fail73:                                    ; preds = %assert_end72
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.65, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !67
  br label %common.ret

assert_end74:                                     ; preds = %assert_end72
  %127 = getelementptr inbounds i64, ptr %matmul.matmul_shape, i64 1, !dbg !67
  %128 = load i64, ptr %127, align 8, !dbg !67
  %129 = icmp eq i64 %128, 3, !dbg !67
  br i1 %129, label %assert_end76, label %assert_fail75, !dbg !67, !prof !16

assert_fail75:                                    ; preds = %assert_end74
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.66, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.2), !dbg !67
  br label %common.ret

assert_end76:                                     ; preds = %assert_end74
  %130 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 6, !dbg !67
  %131 = load i64, ptr %130, align 8, !dbg !67
  %132 = icmp eq i64 %131, 0, !dbg !67
  br i1 %132, label %assert_end78, label %assert_fail77, !dbg !67, !prof !16

assert_fail77:                                    ; preds = %assert_end76
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.67, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.52, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !67
  br label %common.ret

assert_end78:                                     ; preds = %assert_end76
  call void @llvm.dbg.declare(metadata ptr %88, metadata !81, metadata !DIExpression()), !dbg !67
  call void @llvm.assume(i1 true) [ "align"(ptr %88, i64 64) ], !dbg !67
  call void @llvm.dbg.declare(metadata ptr %98, metadata !82, metadata !DIExpression()), !dbg !67
  call void @llvm.assume(i1 true) [ "align"(ptr %98, i64 64) ], !dbg !67
  call void @llvm.dbg.declare(metadata ptr %108, metadata !83, metadata !DIExpression()), !dbg !67
  call void @llvm.assume(i1 true) [ "align"(ptr %108, i64 64) ], !dbg !67
  tail call fastcc void @matmul_compute_(ptr nonnull %88, ptr nonnull %98, ptr nonnull %108), !dbg !67
  br label %common.ret
}

define dllexport noundef i32 @__tvm_ffi_matmul1(ptr noalias nocapture readnone %self_handle, ptr noalias readonly %args, i32 %num_args, ptr noalias nocapture readnone %result) local_unnamed_addr #0 !dbg !84 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %self_handle, metadata !86, metadata !DIExpression()), !dbg !90
  tail call void @llvm.dbg.value(metadata ptr %args, metadata !87, metadata !DIExpression()), !dbg !90
  tail call void @llvm.dbg.value(metadata i32 %num_args, metadata !88, metadata !DIExpression()), !dbg !90
  tail call void @llvm.dbg.value(metadata ptr %result, metadata !89, metadata !DIExpression()), !dbg !90
  %0 = icmp eq i32 %num_args, 3, !dbg !90
  br i1 %0, label %assert_end, label %assert_fail, !dbg !90, !prof !16

common.ret:                                       ; preds = %assert_end78, %assert_fail77, %assert_fail75, %assert_fail73, %assert_fail71, %assert_fail69, %assert_fail67, %assert_fail65, %assert_fail63, %assert_fail61, %assert_fail59, %assert_fail57, %assert_fail55, %assert_fail51, %assert_fail49, %assert_fail47, %assert_fail43, %assert_fail41, %assert_fail37, %assert_fail35, %assert_fail33, %assert_fail31, %assert_fail29, %assert_fail27, %assert_fail25, %assert_fail23, %assert_fail21, %assert_fail19, %assert_fail17, %assert_fail15, %assert_fail10, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail10 ], [ -1, %assert_fail15 ], [ -1, %assert_fail17 ], [ -1, %assert_fail19 ], [ -1, %assert_fail21 ], [ -1, %assert_fail23 ], [ -1, %assert_fail25 ], [ -1, %assert_fail27 ], [ -1, %assert_fail29 ], [ -1, %assert_fail31 ], [ -1, %assert_fail33 ], [ -1, %assert_fail35 ], [ -1, %assert_fail37 ], [ -1, %assert_fail41 ], [ -1, %assert_fail43 ], [ -1, %assert_fail47 ], [ -1, %assert_fail49 ], [ -1, %assert_fail51 ], [ -1, %assert_fail55 ], [ -1, %assert_fail57 ], [ -1, %assert_fail59 ], [ -1, %assert_fail61 ], [ -1, %assert_fail63 ], [ -1, %assert_fail65 ], [ -1, %assert_fail67 ], [ -1, %assert_fail69 ], [ -1, %assert_fail71 ], [ -1, %assert_fail73 ], [ -1, %assert_fail75 ], [ -1, %assert_fail77 ], [ 0, %assert_end78 ]
  ret i32 %common.ret.op, !dbg !90

assert_fail:                                      ; preds = %entry
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.1, ptr nonnull @.str.2, ptr nonnull @.str.3, ptr nonnull @.str.4, ptr nonnull @.str.68, ptr nonnull @.str.6), !dbg !90
  br label %common.ret

assert_end:                                       ; preds = %entry
  %.not = icmp eq ptr %args, null, !dbg !90
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !90, !prof !17

assert_fail1:                                     ; preds = %assert_end
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 4, ptr nonnull @.str.7, ptr nonnull @.str.4, ptr nonnull @.str.68, ptr nonnull @.str.6, ptr null, ptr null), !dbg !90
  br label %common.ret

assert_end2:                                      ; preds = %assert_end
  %h.type_index = load i32, ptr %args, align 4, !dbg !90
  call void @llvm.dbg.value(metadata i32 %h.type_index, metadata !91, metadata !DIExpression()), !dbg !90
  call void @llvm.dbg.value(metadata i32 %h.type_index, metadata !91, metadata !DIExpression()), !dbg !90
  %h.type_index.fr = freeze i32 %h.type_index, !dbg !90
  %1 = icmp sgt i32 %h.type_index.fr, 63, !dbg !90
  br i1 %1, label %assert_end4, label %switch.early.test, !dbg !90

switch.early.test:                                ; preds = %assert_end2
  switch i32 %h.type_index.fr, label %assert_fail3 [
    i32 0, label %if_else
    i32 4, label %if_else
    i32 7, label %if_else
  ], !dbg !90

assert_fail3:                                     ; preds = %switch.early.test
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !90
  br label %common.ret

assert_end4:                                      ; preds = %assert_end2
  %2 = icmp eq i32 %h.type_index.fr, 70, !dbg !90
  br i1 %2, label %if_then, label %if_else, !dbg !90

if_then:                                          ; preds = %assert_end4
  %3 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !90
  %4 = load ptr, ptr %3, align 8, !dbg !90
  %5 = getelementptr inbounds i8, ptr %4, i64 24, !dbg !90
  br label %if_end, !dbg !90

if_else:                                          ; preds = %switch.early.test, %switch.early.test, %switch.early.test, %assert_end4
  %6 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !90
  %7 = load ptr, ptr %6, align 8, !dbg !90
  br label %if_end, !dbg !90

if_end:                                           ; preds = %if_else, %if_then
  %h.handle = phi ptr [ %5, %if_then ], [ %7, %if_else ], !dbg !90
  call void @llvm.dbg.declare(metadata ptr %h.handle, metadata !92, metadata !DIExpression()), !dbg !90
  call void @llvm.dbg.declare(metadata ptr %h.handle, metadata !92, metadata !DIExpression()), !dbg !90
  %8 = getelementptr inbounds %0, ptr %args, i64 1, i32 0, !dbg !90
  %w2.type_index = load i32, ptr %8, align 4, !dbg !90
  call void @llvm.dbg.value(metadata i32 %w2.type_index, metadata !93, metadata !DIExpression()), !dbg !90
  call void @llvm.dbg.value(metadata i32 %w2.type_index, metadata !93, metadata !DIExpression()), !dbg !90
  %w2.type_index.fr = freeze i32 %w2.type_index, !dbg !90
  %9 = icmp sgt i32 %w2.type_index.fr, 63, !dbg !90
  br i1 %9, label %assert_end6, label %switch.early.test79, !dbg !90

switch.early.test79:                              ; preds = %if_end
  switch i32 %w2.type_index.fr, label %assert_fail5 [
    i32 0, label %if_else8
    i32 4, label %if_else8
    i32 7, label %if_else8
  ], !dbg !90

assert_fail5:                                     ; preds = %switch.early.test79
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !90
  br label %common.ret

assert_end6:                                      ; preds = %if_end
  %10 = icmp eq i32 %w2.type_index.fr, 70, !dbg !90
  br i1 %10, label %if_then7, label %if_else8, !dbg !90

if_then7:                                         ; preds = %assert_end6
  %11 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !90
  %12 = load ptr, ptr %11, align 8, !dbg !90
  %13 = getelementptr inbounds i8, ptr %12, i64 24, !dbg !90
  br label %if_end9, !dbg !90

if_else8:                                         ; preds = %switch.early.test79, %switch.early.test79, %switch.early.test79, %assert_end6
  %14 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !90
  %15 = load ptr, ptr %14, align 8, !dbg !90
  br label %if_end9, !dbg !90

if_end9:                                          ; preds = %if_else8, %if_then7
  %w2.handle = phi ptr [ %13, %if_then7 ], [ %15, %if_else8 ], !dbg !90
  call void @llvm.dbg.declare(metadata ptr %w2.handle, metadata !94, metadata !DIExpression()), !dbg !90
  call void @llvm.dbg.declare(metadata ptr %w2.handle, metadata !94, metadata !DIExpression()), !dbg !90
  %16 = getelementptr inbounds %0, ptr %args, i64 2, i32 0, !dbg !90
  %matmul.type_index = load i32, ptr %16, align 4, !dbg !90
  call void @llvm.dbg.value(metadata i32 %matmul.type_index, metadata !95, metadata !DIExpression()), !dbg !90
  call void @llvm.dbg.value(metadata i32 %matmul.type_index, metadata !95, metadata !DIExpression()), !dbg !90
  %matmul.type_index.fr = freeze i32 %matmul.type_index, !dbg !90
  %17 = icmp sgt i32 %matmul.type_index.fr, 63, !dbg !90
  br i1 %17, label %assert_end11, label %switch.early.test80, !dbg !90

switch.early.test80:                              ; preds = %if_end9
  switch i32 %matmul.type_index.fr, label %assert_fail10 [
    i32 0, label %if_else13
    i32 4, label %if_else13
    i32 7, label %if_else13
  ], !dbg !90

assert_fail10:                                    ; preds = %switch.early.test80
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !90
  br label %common.ret

assert_end11:                                     ; preds = %if_end9
  %18 = icmp eq i32 %matmul.type_index.fr, 70, !dbg !90
  br i1 %18, label %if_then12, label %if_else13, !dbg !90

if_then12:                                        ; preds = %assert_end11
  %19 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !90
  %20 = load ptr, ptr %19, align 8, !dbg !90
  %21 = getelementptr inbounds i8, ptr %20, i64 24, !dbg !90
  br label %if_end14, !dbg !90

if_else13:                                        ; preds = %switch.early.test80, %switch.early.test80, %switch.early.test80, %assert_end11
  %22 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !90
  %23 = load ptr, ptr %22, align 8, !dbg !90
  br label %if_end14, !dbg !90

if_end14:                                         ; preds = %if_else13, %if_then12
  %matmul.handle = phi ptr [ %21, %if_then12 ], [ %23, %if_else13 ], !dbg !90
  call void @llvm.dbg.declare(metadata ptr %matmul.handle, metadata !96, metadata !DIExpression()), !dbg !90
  call void @llvm.dbg.declare(metadata ptr %matmul.handle, metadata !96, metadata !DIExpression()), !dbg !90
  %.not81 = icmp eq ptr %h.handle, null, !dbg !90
  br i1 %.not81, label %assert_fail15, label %assert_end16, !dbg !90, !prof !17

assert_fail15:                                    ; preds = %if_end14
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !90
  br label %common.ret

assert_end16:                                     ; preds = %if_end14
  %24 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 2, !dbg !90
  %25 = load i32, ptr %24, align 4, !dbg !90
  %26 = icmp eq i32 %25, 2, !dbg !90
  br i1 %26, label %assert_end18, label %assert_fail17, !dbg !90, !prof !16

assert_fail17:                                    ; preds = %assert_end16
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.69, ptr nonnull @.str.17, ptr nonnull @.str.9, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !90
  br label %common.ret

assert_end18:                                     ; preds = %assert_end16
  %27 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 3, i32 2, !dbg !90
  %28 = load i16, ptr %27, align 2, !dbg !90
  %29 = icmp eq i16 %28, 1, !dbg !90
  %30 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 3, i32 1, !dbg !90
  %31 = load i8, ptr %30, align 1, !dbg !90
  %32 = icmp eq i8 %31, 32, !dbg !90
  %33 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 3, i32 0, !dbg !90
  %34 = load i8, ptr %33, align 1, !dbg !90
  %35 = icmp eq i8 %34, 2, !dbg !90
  %36 = and i1 %32, %35, !dbg !90
  %37 = and i1 %29, %36, !dbg !90
  br i1 %37, label %assert_end20, label %assert_fail19, !dbg !90, !prof !16

assert_fail19:                                    ; preds = %assert_end18
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.69, ptr nonnull @.str.18, ptr nonnull @.str.9, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !90
  br label %common.ret

assert_end20:                                     ; preds = %assert_end18
  %38 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 4, !dbg !90
  %matmul1.h_shape = load ptr, ptr %38, align 8, !dbg !90
  call void @llvm.dbg.declare(metadata ptr %matmul1.h_shape, metadata !97, metadata !DIExpression()), !dbg !90
  call void @llvm.dbg.declare(metadata ptr %matmul1.h_shape, metadata !97, metadata !DIExpression()), !dbg !90
  %39 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 5, !dbg !90
  %matmul1.h_strides = load ptr, ptr %39, align 8, !dbg !90
  call void @llvm.dbg.declare(metadata ptr %matmul1.h_strides, metadata !98, metadata !DIExpression()), !dbg !90
  call void @llvm.dbg.declare(metadata ptr %matmul1.h_strides, metadata !98, metadata !DIExpression()), !dbg !90
  %40 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 1, i32 0, !dbg !90
  %41 = load i32, ptr %40, align 4, !dbg !90
  %42 = icmp eq i32 %41, 1, !dbg !90
  br i1 %42, label %assert_end22, label %assert_fail21, !dbg !90, !prof !16

assert_fail21:                                    ; preds = %assert_end20
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.69, ptr nonnull @.str.20, ptr nonnull @.str.9, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !90
  br label %common.ret

assert_end22:                                     ; preds = %assert_end20
  %43 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 1, i32 1, !dbg !90
  %dev_id = load i32, ptr %43, align 4, !dbg !90
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !99, metadata !DIExpression()), !dbg !90
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !99, metadata !DIExpression()), !dbg !90
  %.not82 = icmp eq ptr %w2.handle, null, !dbg !90
  br i1 %.not82, label %assert_fail23, label %assert_end24, !dbg !90, !prof !17

assert_fail23:                                    ; preds = %assert_end22
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !90
  br label %common.ret

assert_end24:                                     ; preds = %assert_end22
  %44 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 2, !dbg !90
  %45 = load i32, ptr %44, align 4, !dbg !90
  %46 = icmp eq i32 %45, 2, !dbg !90
  br i1 %46, label %assert_end26, label %assert_fail25, !dbg !90, !prof !16

assert_fail25:                                    ; preds = %assert_end24
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.70, ptr nonnull @.str.17, ptr nonnull @.str.12, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !90
  br label %common.ret

assert_end26:                                     ; preds = %assert_end24
  %47 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 3, i32 2, !dbg !90
  %48 = load i16, ptr %47, align 2, !dbg !90
  %49 = icmp eq i16 %48, 1, !dbg !90
  %50 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 3, i32 1, !dbg !90
  %51 = load i8, ptr %50, align 1, !dbg !90
  %52 = icmp eq i8 %51, 32, !dbg !90
  %53 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 3, i32 0, !dbg !90
  %54 = load i8, ptr %53, align 1, !dbg !90
  %55 = icmp eq i8 %54, 2, !dbg !90
  %56 = and i1 %52, %55, !dbg !90
  %57 = and i1 %49, %56, !dbg !90
  br i1 %57, label %assert_end28, label %assert_fail27, !dbg !90, !prof !16

assert_fail27:                                    ; preds = %assert_end26
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.70, ptr nonnull @.str.18, ptr nonnull @.str.12, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !90
  br label %common.ret

assert_end28:                                     ; preds = %assert_end26
  %58 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 4, !dbg !90
  %matmul1.w2_shape = load ptr, ptr %58, align 8, !dbg !90
  call void @llvm.dbg.declare(metadata ptr %matmul1.w2_shape, metadata !100, metadata !DIExpression()), !dbg !90
  call void @llvm.dbg.declare(metadata ptr %matmul1.w2_shape, metadata !100, metadata !DIExpression()), !dbg !90
  %59 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 5, !dbg !90
  %matmul1.w2_strides = load ptr, ptr %59, align 8, !dbg !90
  call void @llvm.dbg.declare(metadata ptr %matmul1.w2_strides, metadata !101, metadata !DIExpression()), !dbg !90
  call void @llvm.dbg.declare(metadata ptr %matmul1.w2_strides, metadata !101, metadata !DIExpression()), !dbg !90
  %60 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 1, i32 0, !dbg !90
  %61 = load i32, ptr %60, align 4, !dbg !90
  %62 = icmp eq i32 %61, 1, !dbg !90
  br i1 %62, label %assert_end30, label %assert_fail29, !dbg !90, !prof !16

assert_fail29:                                    ; preds = %assert_end28
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.70, ptr nonnull @.str.20, ptr nonnull @.str.12, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !90
  br label %common.ret

assert_end30:                                     ; preds = %assert_end28
  %.not83 = icmp eq ptr %matmul.handle, null, !dbg !90
  br i1 %.not83, label %assert_fail31, label %assert_end32, !dbg !90, !prof !17

assert_fail31:                                    ; preds = %assert_end30
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !90
  br label %common.ret

assert_end32:                                     ; preds = %assert_end30
  %63 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 2, !dbg !90
  %64 = load i32, ptr %63, align 4, !dbg !90
  %65 = icmp eq i32 %64, 2, !dbg !90
  br i1 %65, label %assert_end34, label %assert_fail33, !dbg !90, !prof !16

assert_fail33:                                    ; preds = %assert_end32
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.55, ptr nonnull @.str.17, ptr nonnull @.str.13, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !90
  br label %common.ret

assert_end34:                                     ; preds = %assert_end32
  %66 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 3, i32 2, !dbg !90
  %67 = load i16, ptr %66, align 2, !dbg !90
  %68 = icmp eq i16 %67, 1, !dbg !90
  %69 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 3, i32 1, !dbg !90
  %70 = load i8, ptr %69, align 1, !dbg !90
  %71 = icmp eq i8 %70, 32, !dbg !90
  %72 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 3, i32 0, !dbg !90
  %73 = load i8, ptr %72, align 1, !dbg !90
  %74 = icmp eq i8 %73, 2, !dbg !90
  %75 = and i1 %71, %74, !dbg !90
  %76 = and i1 %68, %75, !dbg !90
  br i1 %76, label %assert_end36, label %assert_fail35, !dbg !90, !prof !16

assert_fail35:                                    ; preds = %assert_end34
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.55, ptr nonnull @.str.18, ptr nonnull @.str.13, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !90
  br label %common.ret

assert_end36:                                     ; preds = %assert_end34
  %77 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 4, !dbg !90
  %matmul1.matmul_shape = load ptr, ptr %77, align 8, !dbg !90
  call void @llvm.dbg.declare(metadata ptr %matmul1.matmul_shape, metadata !102, metadata !DIExpression()), !dbg !90
  call void @llvm.dbg.declare(metadata ptr %matmul1.matmul_shape, metadata !102, metadata !DIExpression()), !dbg !90
  %78 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 5, !dbg !90
  %matmul1.matmul_strides = load ptr, ptr %78, align 8, !dbg !90
  call void @llvm.dbg.declare(metadata ptr %matmul1.matmul_strides, metadata !103, metadata !DIExpression()), !dbg !90
  call void @llvm.dbg.declare(metadata ptr %matmul1.matmul_strides, metadata !103, metadata !DIExpression()), !dbg !90
  %79 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 1, i32 0, !dbg !90
  %80 = load i32, ptr %79, align 4, !dbg !90
  %81 = icmp eq i32 %80, 1, !dbg !90
  br i1 %81, label %assert_end38, label %assert_fail37, !dbg !90, !prof !16

assert_fail37:                                    ; preds = %assert_end36
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.55, ptr nonnull @.str.20, ptr nonnull @.str.13, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !90
  br label %common.ret

assert_end38:                                     ; preds = %assert_end36
  %.not84 = icmp eq ptr %matmul1.h_strides, null, !dbg !90
  br i1 %.not84, label %if_end40, label %if_then39, !dbg !90, !prof !17

if_then39:                                        ; preds = %assert_end38
  %82 = load i64, ptr %matmul1.h_strides, align 8, !dbg !90
  %83 = icmp eq i64 %82, 3, !dbg !90
  %84 = getelementptr inbounds i64, ptr %matmul1.h_strides, i64 1, !dbg !90
  %85 = load i64, ptr %84, align 8, !dbg !90
  %86 = icmp eq i64 %85, 1, !dbg !90
  %87 = and i1 %83, %86, !dbg !90
  br i1 %87, label %if_end40, label %assert_fail41, !dbg !90, !prof !16

if_end40:                                         ; preds = %if_then39, %assert_end38
  %88 = load ptr, ptr %h.handle, align 8, !dbg !90
  %.not85 = icmp eq ptr %88, null, !dbg !90
  br i1 %.not85, label %assert_fail43, label %assert_end44, !dbg !90, !prof !17

assert_fail41:                                    ; preds = %if_then39
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.69, ptr nonnull @.str.24, ptr nonnull @.str.9, ptr nonnull @.str.68, ptr nonnull @.str.25, ptr null), !dbg !90
  br label %common.ret

assert_fail43:                                    ; preds = %if_end40
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.69, ptr nonnull @.str.26, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.68, ptr nonnull @.str.27), !dbg !90
  br label %common.ret

assert_end44:                                     ; preds = %if_end40
  %.not86 = icmp eq ptr %matmul1.w2_strides, null, !dbg !90
  br i1 %.not86, label %if_end46, label %if_then45, !dbg !90, !prof !17

if_then45:                                        ; preds = %assert_end44
  %89 = load i64, ptr %matmul1.w2_strides, align 8, !dbg !90
  %90 = icmp eq i64 %89, 2, !dbg !90
  %91 = getelementptr inbounds i64, ptr %matmul1.w2_strides, i64 1, !dbg !90
  %92 = load i64, ptr %91, align 8, !dbg !90
  %93 = icmp eq i64 %92, 1, !dbg !90
  %94 = and i1 %90, %93, !dbg !90
  br i1 %94, label %if_end46, label %assert_fail47, !dbg !90, !prof !16

if_end46:                                         ; preds = %if_then45, %assert_end44
  %95 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 1, i32 1, !dbg !90
  %96 = load i32, ptr %95, align 4, !dbg !90
  %97 = icmp eq i32 %dev_id, %96, !dbg !90
  br i1 %97, label %assert_end50, label %assert_fail49, !dbg !90, !prof !16

assert_fail47:                                    ; preds = %if_then45
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.70, ptr nonnull @.str.24, ptr nonnull @.str.12, ptr nonnull @.str.68, ptr nonnull @.str.25, ptr null), !dbg !90
  br label %common.ret

assert_fail49:                                    ; preds = %if_end46
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.71, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.68, ptr nonnull @.str.30, ptr nonnull @.str.72), !dbg !90
  br label %common.ret

assert_end50:                                     ; preds = %if_end46
  %98 = load ptr, ptr %w2.handle, align 8, !dbg !90
  %.not87 = icmp eq ptr %98, null, !dbg !90
  br i1 %.not87, label %assert_fail51, label %assert_end52, !dbg !90, !prof !17

assert_fail51:                                    ; preds = %assert_end50
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.70, ptr nonnull @.str.26, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.68, ptr nonnull @.str.27), !dbg !90
  br label %common.ret

assert_end52:                                     ; preds = %assert_end50
  %.not88 = icmp eq ptr %matmul1.matmul_strides, null, !dbg !90
  br i1 %.not88, label %if_end54, label %if_then53, !dbg !90, !prof !17

if_then53:                                        ; preds = %assert_end52
  %99 = load i64, ptr %matmul1.matmul_strides, align 8, !dbg !90
  %100 = icmp eq i64 %99, 2, !dbg !90
  %101 = getelementptr inbounds i64, ptr %matmul1.matmul_strides, i64 1, !dbg !90
  %102 = load i64, ptr %101, align 8, !dbg !90
  %103 = icmp eq i64 %102, 1, !dbg !90
  %104 = and i1 %100, %103, !dbg !90
  br i1 %104, label %if_end54, label %assert_fail55, !dbg !90, !prof !16

if_end54:                                         ; preds = %if_then53, %assert_end52
  %105 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 1, i32 1, !dbg !90
  %106 = load i32, ptr %105, align 4, !dbg !90
  %107 = icmp eq i32 %dev_id, %106, !dbg !90
  br i1 %107, label %assert_end58, label %assert_fail57, !dbg !90, !prof !16

assert_fail55:                                    ; preds = %if_then53
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.55, ptr nonnull @.str.24, ptr nonnull @.str.13, ptr nonnull @.str.68, ptr nonnull @.str.25, ptr null), !dbg !90
  br label %common.ret

assert_fail57:                                    ; preds = %if_end54
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.58, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.68, ptr nonnull @.str.30, ptr nonnull @.str.72), !dbg !90
  br label %common.ret

assert_end58:                                     ; preds = %if_end54
  %108 = load ptr, ptr %matmul.handle, align 8, !dbg !90
  %.not89 = icmp eq ptr %108, null, !dbg !90
  br i1 %.not89, label %assert_fail59, label %assert_end60, !dbg !90, !prof !17

assert_fail59:                                    ; preds = %assert_end58
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.55, ptr nonnull @.str.26, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.68, ptr nonnull @.str.27), !dbg !90
  br label %common.ret

assert_end60:                                     ; preds = %assert_end58
  %109 = load i64, ptr %matmul1.h_shape, align 8, !dbg !90
  %110 = icmp eq i64 %109, 2, !dbg !90
  br i1 %110, label %assert_end62, label %assert_fail61, !dbg !90, !prof !16

assert_fail61:                                    ; preds = %assert_end60
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.73, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !90
  br label %common.ret

assert_end62:                                     ; preds = %assert_end60
  %111 = getelementptr inbounds i64, ptr %matmul1.h_shape, i64 1, !dbg !90
  %112 = load i64, ptr %111, align 8, !dbg !90
  %113 = icmp eq i64 %112, 3, !dbg !90
  br i1 %113, label %assert_end64, label %assert_fail63, !dbg !90, !prof !16

assert_fail63:                                    ; preds = %assert_end62
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.74, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.2), !dbg !90
  br label %common.ret

assert_end64:                                     ; preds = %assert_end62
  %114 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 6, !dbg !90
  %115 = load i64, ptr %114, align 8, !dbg !90
  %116 = icmp eq i64 %115, 0, !dbg !90
  br i1 %116, label %assert_end66, label %assert_fail65, !dbg !90, !prof !16

assert_fail65:                                    ; preds = %assert_end64
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.75, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !90
  br label %common.ret

assert_end66:                                     ; preds = %assert_end64
  %117 = load i64, ptr %matmul1.w2_shape, align 8, !dbg !90
  %118 = icmp eq i64 %117, 3, !dbg !90
  br i1 %118, label %assert_end68, label %assert_fail67, !dbg !90, !prof !16

assert_fail67:                                    ; preds = %assert_end66
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.76, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.2), !dbg !90
  br label %common.ret

assert_end68:                                     ; preds = %assert_end66
  %119 = getelementptr inbounds i64, ptr %matmul1.w2_shape, i64 1, !dbg !90
  %120 = load i64, ptr %119, align 8, !dbg !90
  %121 = icmp eq i64 %120, 2, !dbg !90
  br i1 %121, label %assert_end70, label %assert_fail69, !dbg !90, !prof !16

assert_fail69:                                    ; preds = %assert_end68
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.77, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !90
  br label %common.ret

assert_end70:                                     ; preds = %assert_end68
  %122 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 6, !dbg !90
  %123 = load i64, ptr %122, align 8, !dbg !90
  %124 = icmp eq i64 %123, 0, !dbg !90
  br i1 %124, label %assert_end72, label %assert_fail71, !dbg !90, !prof !16

assert_fail71:                                    ; preds = %assert_end70
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.78, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !90
  br label %common.ret

assert_end72:                                     ; preds = %assert_end70
  %125 = load i64, ptr %matmul1.matmul_shape, align 8, !dbg !90
  %126 = icmp eq i64 %125, 2, !dbg !90
  br i1 %126, label %assert_end74, label %assert_fail73, !dbg !90, !prof !16

assert_fail73:                                    ; preds = %assert_end72
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.65, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !90
  br label %common.ret

assert_end74:                                     ; preds = %assert_end72
  %127 = getelementptr inbounds i64, ptr %matmul1.matmul_shape, i64 1, !dbg !90
  %128 = load i64, ptr %127, align 8, !dbg !90
  %129 = icmp eq i64 %128, 2, !dbg !90
  br i1 %129, label %assert_end76, label %assert_fail75, !dbg !90, !prof !16

assert_fail75:                                    ; preds = %assert_end74
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.66, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !90
  br label %common.ret

assert_end76:                                     ; preds = %assert_end74
  %130 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 6, !dbg !90
  %131 = load i64, ptr %130, align 8, !dbg !90
  %132 = icmp eq i64 %131, 0, !dbg !90
  br i1 %132, label %assert_end78, label %assert_fail77, !dbg !90, !prof !16

assert_fail77:                                    ; preds = %assert_end76
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.67, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.68, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !90
  br label %common.ret

assert_end78:                                     ; preds = %assert_end76
  call void @llvm.dbg.declare(metadata ptr %88, metadata !104, metadata !DIExpression()), !dbg !90
  call void @llvm.assume(i1 true) [ "align"(ptr %88, i64 64) ], !dbg !90
  call void @llvm.dbg.declare(metadata ptr %98, metadata !105, metadata !DIExpression()), !dbg !90
  call void @llvm.assume(i1 true) [ "align"(ptr %98, i64 64) ], !dbg !90
  call void @llvm.dbg.declare(metadata ptr %108, metadata !106, metadata !DIExpression()), !dbg !90
  call void @llvm.assume(i1 true) [ "align"(ptr %108, i64 64) ], !dbg !90
  tail call fastcc void @matmul1_compute_(ptr nonnull %88, ptr nonnull %98, ptr nonnull %108), !dbg !90
  br label %common.ret
}

define dllexport noundef i32 @__tvm_ffi_relu(ptr noalias nocapture readnone %self_handle, ptr noalias readonly %args, i32 %num_args, ptr noalias nocapture readnone %result) local_unnamed_addr #0 !dbg !107 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %self_handle, metadata !109, metadata !DIExpression()), !dbg !113
  tail call void @llvm.dbg.value(metadata ptr %args, metadata !110, metadata !DIExpression()), !dbg !113
  tail call void @llvm.dbg.value(metadata i32 %num_args, metadata !111, metadata !DIExpression()), !dbg !113
  tail call void @llvm.dbg.value(metadata ptr %result, metadata !112, metadata !DIExpression()), !dbg !113
  %0 = icmp eq i32 %num_args, 2, !dbg !113
  br i1 %0, label %assert_end, label %assert_fail, !dbg !113, !prof !16

common.ret:                                       ; preds = %assert_end51, %assert_fail50, %assert_fail48, %assert_fail46, %assert_fail44, %assert_fail42, %assert_fail40, %assert_fail38, %assert_fail36, %assert_fail34, %assert_fail30, %assert_fail28, %assert_fail24, %assert_fail22, %assert_fail20, %assert_fail18, %assert_fail16, %assert_fail14, %assert_fail12, %assert_fail10, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail10 ], [ -1, %assert_fail12 ], [ -1, %assert_fail14 ], [ -1, %assert_fail16 ], [ -1, %assert_fail18 ], [ -1, %assert_fail20 ], [ -1, %assert_fail22 ], [ -1, %assert_fail24 ], [ -1, %assert_fail28 ], [ -1, %assert_fail30 ], [ -1, %assert_fail34 ], [ -1, %assert_fail36 ], [ -1, %assert_fail38 ], [ -1, %assert_fail40 ], [ -1, %assert_fail42 ], [ -1, %assert_fail44 ], [ -1, %assert_fail46 ], [ -1, %assert_fail48 ], [ -1, %assert_fail50 ], [ 0, %assert_end51 ]
  ret i32 %common.ret.op, !dbg !113

assert_fail:                                      ; preds = %entry
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.1, ptr nonnull @.str.13, ptr nonnull @.str.3, ptr nonnull @.str.4, ptr nonnull @.str.79, ptr nonnull @.str.6), !dbg !113
  br label %common.ret

assert_end:                                       ; preds = %entry
  %.not = icmp eq ptr %args, null, !dbg !113
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !113, !prof !17

assert_fail1:                                     ; preds = %assert_end
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 4, ptr nonnull @.str.7, ptr nonnull @.str.4, ptr nonnull @.str.79, ptr nonnull @.str.6, ptr null, ptr null), !dbg !113
  br label %common.ret

assert_end2:                                      ; preds = %assert_end
  %z1.type_index = load i32, ptr %args, align 4, !dbg !113
  call void @llvm.dbg.value(metadata i32 %z1.type_index, metadata !114, metadata !DIExpression()), !dbg !113
  call void @llvm.dbg.value(metadata i32 %z1.type_index, metadata !114, metadata !DIExpression()), !dbg !113
  %z1.type_index.fr = freeze i32 %z1.type_index, !dbg !113
  %1 = icmp sgt i32 %z1.type_index.fr, 63, !dbg !113
  br i1 %1, label %assert_end4, label %switch.early.test, !dbg !113

switch.early.test:                                ; preds = %assert_end2
  switch i32 %z1.type_index.fr, label %assert_fail3 [
    i32 0, label %if_else
    i32 4, label %if_else
    i32 7, label %if_else
  ], !dbg !113

assert_fail3:                                     ; preds = %switch.early.test
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !113
  br label %common.ret

assert_end4:                                      ; preds = %assert_end2
  %2 = icmp eq i32 %z1.type_index.fr, 70, !dbg !113
  br i1 %2, label %if_then, label %if_else, !dbg !113

if_then:                                          ; preds = %assert_end4
  %3 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !113
  %4 = load ptr, ptr %3, align 8, !dbg !113
  %5 = getelementptr inbounds i8, ptr %4, i64 24, !dbg !113
  br label %if_end, !dbg !113

if_else:                                          ; preds = %switch.early.test, %switch.early.test, %switch.early.test, %assert_end4
  %6 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !113
  %7 = load ptr, ptr %6, align 8, !dbg !113
  br label %if_end, !dbg !113

if_end:                                           ; preds = %if_else, %if_then
  %z1.handle = phi ptr [ %5, %if_then ], [ %7, %if_else ], !dbg !113
  call void @llvm.dbg.declare(metadata ptr %z1.handle, metadata !115, metadata !DIExpression()), !dbg !113
  call void @llvm.dbg.declare(metadata ptr %z1.handle, metadata !115, metadata !DIExpression()), !dbg !113
  %8 = getelementptr inbounds %0, ptr %args, i64 1, i32 0, !dbg !113
  %compute.type_index = load i32, ptr %8, align 4, !dbg !113
  call void @llvm.dbg.value(metadata i32 %compute.type_index, metadata !116, metadata !DIExpression()), !dbg !113
  call void @llvm.dbg.value(metadata i32 %compute.type_index, metadata !116, metadata !DIExpression()), !dbg !113
  %compute.type_index.fr = freeze i32 %compute.type_index, !dbg !113
  %9 = icmp sgt i32 %compute.type_index.fr, 63, !dbg !113
  br i1 %9, label %assert_end6, label %switch.early.test52, !dbg !113

switch.early.test52:                              ; preds = %if_end
  switch i32 %compute.type_index.fr, label %assert_fail5 [
    i32 0, label %if_else8
    i32 4, label %if_else8
    i32 7, label %if_else8
  ], !dbg !113

assert_fail5:                                     ; preds = %switch.early.test52
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !113
  br label %common.ret

assert_end6:                                      ; preds = %if_end
  %10 = icmp eq i32 %compute.type_index.fr, 70, !dbg !113
  br i1 %10, label %if_then7, label %if_else8, !dbg !113

if_then7:                                         ; preds = %assert_end6
  %11 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !113
  %12 = load ptr, ptr %11, align 8, !dbg !113
  %13 = getelementptr inbounds i8, ptr %12, i64 24, !dbg !113
  br label %if_end9, !dbg !113

if_else8:                                         ; preds = %switch.early.test52, %switch.early.test52, %switch.early.test52, %assert_end6
  %14 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !113
  %15 = load ptr, ptr %14, align 8, !dbg !113
  br label %if_end9, !dbg !113

if_end9:                                          ; preds = %if_else8, %if_then7
  %compute.handle = phi ptr [ %13, %if_then7 ], [ %15, %if_else8 ], !dbg !113
  call void @llvm.dbg.declare(metadata ptr %compute.handle, metadata !117, metadata !DIExpression()), !dbg !113
  call void @llvm.dbg.declare(metadata ptr %compute.handle, metadata !117, metadata !DIExpression()), !dbg !113
  %.not53 = icmp eq ptr %z1.handle, null, !dbg !113
  br i1 %.not53, label %assert_fail10, label %assert_end11, !dbg !113, !prof !17

assert_fail10:                                    ; preds = %if_end9
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !113
  br label %common.ret

assert_end11:                                     ; preds = %if_end9
  %16 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 2, !dbg !113
  %17 = load i32, ptr %16, align 4, !dbg !113
  %18 = icmp eq i32 %17, 2, !dbg !113
  br i1 %18, label %assert_end13, label %assert_fail12, !dbg !113, !prof !16

assert_fail12:                                    ; preds = %assert_end11
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.80, ptr nonnull @.str.17, ptr nonnull @.str.9, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !113
  br label %common.ret

assert_end13:                                     ; preds = %assert_end11
  %19 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 3, i32 2, !dbg !113
  %20 = load i16, ptr %19, align 2, !dbg !113
  %21 = icmp eq i16 %20, 1, !dbg !113
  %22 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 3, i32 1, !dbg !113
  %23 = load i8, ptr %22, align 1, !dbg !113
  %24 = icmp eq i8 %23, 32, !dbg !113
  %25 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 3, i32 0, !dbg !113
  %26 = load i8, ptr %25, align 1, !dbg !113
  %27 = icmp eq i8 %26, 2, !dbg !113
  %28 = and i1 %24, %27, !dbg !113
  %29 = and i1 %21, %28, !dbg !113
  br i1 %29, label %assert_end15, label %assert_fail14, !dbg !113, !prof !16

assert_fail14:                                    ; preds = %assert_end13
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.80, ptr nonnull @.str.18, ptr nonnull @.str.9, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !113
  br label %common.ret

assert_end15:                                     ; preds = %assert_end13
  %30 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 4, !dbg !113
  %relu.z1_shape = load ptr, ptr %30, align 8, !dbg !113
  call void @llvm.dbg.declare(metadata ptr %relu.z1_shape, metadata !118, metadata !DIExpression()), !dbg !113
  call void @llvm.dbg.declare(metadata ptr %relu.z1_shape, metadata !118, metadata !DIExpression()), !dbg !113
  %31 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 5, !dbg !113
  %relu.z1_strides = load ptr, ptr %31, align 8, !dbg !113
  call void @llvm.dbg.declare(metadata ptr %relu.z1_strides, metadata !119, metadata !DIExpression()), !dbg !113
  call void @llvm.dbg.declare(metadata ptr %relu.z1_strides, metadata !119, metadata !DIExpression()), !dbg !113
  %32 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 1, i32 0, !dbg !113
  %33 = load i32, ptr %32, align 4, !dbg !113
  %34 = icmp eq i32 %33, 1, !dbg !113
  br i1 %34, label %assert_end17, label %assert_fail16, !dbg !113, !prof !16

assert_fail16:                                    ; preds = %assert_end15
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.80, ptr nonnull @.str.20, ptr nonnull @.str.9, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !113
  br label %common.ret

assert_end17:                                     ; preds = %assert_end15
  %35 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 1, i32 1, !dbg !113
  %dev_id = load i32, ptr %35, align 4, !dbg !113
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !120, metadata !DIExpression()), !dbg !113
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !120, metadata !DIExpression()), !dbg !113
  %.not54 = icmp eq ptr %compute.handle, null, !dbg !113
  br i1 %.not54, label %assert_fail18, label %assert_end19, !dbg !113, !prof !17

assert_fail18:                                    ; preds = %assert_end17
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !113
  br label %common.ret

assert_end19:                                     ; preds = %assert_end17
  %36 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 2, !dbg !113
  %37 = load i32, ptr %36, align 4, !dbg !113
  %38 = icmp eq i32 %37, 2, !dbg !113
  br i1 %38, label %assert_end21, label %assert_fail20, !dbg !113, !prof !16

assert_fail20:                                    ; preds = %assert_end19
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.81, ptr nonnull @.str.17, ptr nonnull @.str.12, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !113
  br label %common.ret

assert_end21:                                     ; preds = %assert_end19
  %39 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 3, i32 2, !dbg !113
  %40 = load i16, ptr %39, align 2, !dbg !113
  %41 = icmp eq i16 %40, 1, !dbg !113
  %42 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 3, i32 1, !dbg !113
  %43 = load i8, ptr %42, align 1, !dbg !113
  %44 = icmp eq i8 %43, 32, !dbg !113
  %45 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 3, i32 0, !dbg !113
  %46 = load i8, ptr %45, align 1, !dbg !113
  %47 = icmp eq i8 %46, 2, !dbg !113
  %48 = and i1 %44, %47, !dbg !113
  %49 = and i1 %41, %48, !dbg !113
  br i1 %49, label %assert_end23, label %assert_fail22, !dbg !113, !prof !16

assert_fail22:                                    ; preds = %assert_end21
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.81, ptr nonnull @.str.18, ptr nonnull @.str.12, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !113
  br label %common.ret

assert_end23:                                     ; preds = %assert_end21
  %50 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 4, !dbg !113
  %relu.compute_shape = load ptr, ptr %50, align 8, !dbg !113
  call void @llvm.dbg.declare(metadata ptr %relu.compute_shape, metadata !121, metadata !DIExpression()), !dbg !113
  call void @llvm.dbg.declare(metadata ptr %relu.compute_shape, metadata !121, metadata !DIExpression()), !dbg !113
  %51 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 5, !dbg !113
  %relu.compute_strides = load ptr, ptr %51, align 8, !dbg !113
  call void @llvm.dbg.declare(metadata ptr %relu.compute_strides, metadata !122, metadata !DIExpression()), !dbg !113
  call void @llvm.dbg.declare(metadata ptr %relu.compute_strides, metadata !122, metadata !DIExpression()), !dbg !113
  %52 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 1, i32 0, !dbg !113
  %53 = load i32, ptr %52, align 4, !dbg !113
  %54 = icmp eq i32 %53, 1, !dbg !113
  br i1 %54, label %assert_end25, label %assert_fail24, !dbg !113, !prof !16

assert_fail24:                                    ; preds = %assert_end23
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.81, ptr nonnull @.str.20, ptr nonnull @.str.12, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !113
  br label %common.ret

assert_end25:                                     ; preds = %assert_end23
  %.not55 = icmp eq ptr %relu.z1_strides, null, !dbg !113
  br i1 %.not55, label %if_end27, label %if_then26, !dbg !113, !prof !17

if_then26:                                        ; preds = %assert_end25
  %55 = load i64, ptr %relu.z1_strides, align 8, !dbg !113
  %56 = icmp eq i64 %55, 3, !dbg !113
  %57 = getelementptr inbounds i64, ptr %relu.z1_strides, i64 1, !dbg !113
  %58 = load i64, ptr %57, align 8, !dbg !113
  %59 = icmp eq i64 %58, 1, !dbg !113
  %60 = and i1 %56, %59, !dbg !113
  br i1 %60, label %if_end27, label %assert_fail28, !dbg !113, !prof !16

if_end27:                                         ; preds = %if_then26, %assert_end25
  %61 = load ptr, ptr %z1.handle, align 8, !dbg !113
  %.not56 = icmp eq ptr %61, null, !dbg !113
  br i1 %.not56, label %assert_fail30, label %assert_end31, !dbg !113, !prof !17

assert_fail28:                                    ; preds = %if_then26
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.80, ptr nonnull @.str.24, ptr nonnull @.str.9, ptr nonnull @.str.79, ptr nonnull @.str.25, ptr null), !dbg !113
  br label %common.ret

assert_fail30:                                    ; preds = %if_end27
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.80, ptr nonnull @.str.26, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.79, ptr nonnull @.str.27), !dbg !113
  br label %common.ret

assert_end31:                                     ; preds = %if_end27
  %.not57 = icmp eq ptr %relu.compute_strides, null, !dbg !113
  br i1 %.not57, label %if_end33, label %if_then32, !dbg !113, !prof !17

if_then32:                                        ; preds = %assert_end31
  %62 = load i64, ptr %relu.compute_strides, align 8, !dbg !113
  %63 = icmp eq i64 %62, 3, !dbg !113
  %64 = getelementptr inbounds i64, ptr %relu.compute_strides, i64 1, !dbg !113
  %65 = load i64, ptr %64, align 8, !dbg !113
  %66 = icmp eq i64 %65, 1, !dbg !113
  %67 = and i1 %63, %66, !dbg !113
  br i1 %67, label %if_end33, label %assert_fail34, !dbg !113, !prof !16

if_end33:                                         ; preds = %if_then32, %assert_end31
  %68 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 1, i32 1, !dbg !113
  %69 = load i32, ptr %68, align 4, !dbg !113
  %70 = icmp eq i32 %dev_id, %69, !dbg !113
  br i1 %70, label %assert_end37, label %assert_fail36, !dbg !113, !prof !16

assert_fail34:                                    ; preds = %if_then32
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.81, ptr nonnull @.str.24, ptr nonnull @.str.12, ptr nonnull @.str.79, ptr nonnull @.str.25, ptr null), !dbg !113
  br label %common.ret

assert_fail36:                                    ; preds = %if_end33
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.82, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.79, ptr nonnull @.str.30, ptr nonnull @.str.83), !dbg !113
  br label %common.ret

assert_end37:                                     ; preds = %if_end33
  %71 = load ptr, ptr %compute.handle, align 8, !dbg !113
  %.not58 = icmp eq ptr %71, null, !dbg !113
  br i1 %.not58, label %assert_fail38, label %assert_end39, !dbg !113, !prof !17

assert_fail38:                                    ; preds = %assert_end37
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.81, ptr nonnull @.str.26, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.79, ptr nonnull @.str.27), !dbg !113
  br label %common.ret

assert_end39:                                     ; preds = %assert_end37
  %72 = load i64, ptr %relu.z1_shape, align 8, !dbg !113
  %73 = icmp eq i64 %72, 2, !dbg !113
  br i1 %73, label %assert_end41, label %assert_fail40, !dbg !113, !prof !16

assert_fail40:                                    ; preds = %assert_end39
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.84, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !113
  br label %common.ret

assert_end41:                                     ; preds = %assert_end39
  %74 = getelementptr inbounds i64, ptr %relu.z1_shape, i64 1, !dbg !113
  %75 = load i64, ptr %74, align 8, !dbg !113
  %76 = icmp eq i64 %75, 3, !dbg !113
  br i1 %76, label %assert_end43, label %assert_fail42, !dbg !113, !prof !16

assert_fail42:                                    ; preds = %assert_end41
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.85, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.2), !dbg !113
  br label %common.ret

assert_end43:                                     ; preds = %assert_end41
  %77 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 6, !dbg !113
  %78 = load i64, ptr %77, align 8, !dbg !113
  %79 = icmp eq i64 %78, 0, !dbg !113
  br i1 %79, label %assert_end45, label %assert_fail44, !dbg !113, !prof !16

assert_fail44:                                    ; preds = %assert_end43
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.86, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !113
  br label %common.ret

assert_end45:                                     ; preds = %assert_end43
  %80 = load i64, ptr %relu.compute_shape, align 8, !dbg !113
  %81 = icmp eq i64 %80, 2, !dbg !113
  br i1 %81, label %assert_end47, label %assert_fail46, !dbg !113, !prof !16

assert_fail46:                                    ; preds = %assert_end45
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.87, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !113
  br label %common.ret

assert_end47:                                     ; preds = %assert_end45
  %82 = getelementptr inbounds i64, ptr %relu.compute_shape, i64 1, !dbg !113
  %83 = load i64, ptr %82, align 8, !dbg !113
  %84 = icmp eq i64 %83, 3, !dbg !113
  br i1 %84, label %assert_end49, label %assert_fail48, !dbg !113, !prof !16

assert_fail48:                                    ; preds = %assert_end47
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.88, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.2), !dbg !113
  br label %common.ret

assert_end49:                                     ; preds = %assert_end47
  %85 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 6, !dbg !113
  %86 = load i64, ptr %85, align 8, !dbg !113
  %87 = icmp eq i64 %86, 0, !dbg !113
  br i1 %87, label %assert_end51, label %assert_fail50, !dbg !113, !prof !16

assert_fail50:                                    ; preds = %assert_end49
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.89, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.79, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !113
  br label %common.ret

assert_end51:                                     ; preds = %assert_end49
  call void @llvm.dbg.declare(metadata ptr %61, metadata !123, metadata !DIExpression()), !dbg !113
  call void @llvm.assume(i1 true) [ "align"(ptr %61, i64 64) ], !dbg !113
  call void @llvm.dbg.declare(metadata ptr %71, metadata !124, metadata !DIExpression()), !dbg !113
  call void @llvm.assume(i1 true) [ "align"(ptr %71, i64 64) ], !dbg !113
  tail call fastcc void @relu_compute_(ptr nonnull %61, ptr nonnull %71), !dbg !113
  br label %common.ret
}

; Function Attrs: noinline
define internal fastcc void @__tvm_set_raised_6(ptr %0, i32 %1, ptr %2, ptr %3, ptr %4, ptr %5, ptr %6, ptr %7) unnamed_addr #1 {
entry:
  %8 = alloca [6 x ptr], align 8
  store ptr %2, ptr %8, align 8
  %9 = getelementptr inbounds [6 x ptr], ptr %8, i64 0, i64 1
  store ptr %3, ptr %9, align 8
  %10 = getelementptr inbounds [6 x ptr], ptr %8, i64 0, i64 2
  store ptr %4, ptr %10, align 8
  %11 = getelementptr inbounds [6 x ptr], ptr %8, i64 0, i64 3
  store ptr %5, ptr %11, align 8
  %12 = getelementptr inbounds [6 x ptr], ptr %8, i64 0, i64 4
  store ptr %6, ptr %12, align 8
  %13 = getelementptr inbounds [6 x ptr], ptr %8, i64 0, i64 5
  store ptr %7, ptr %13, align 8
  call void @TVMFFIErrorSetRaisedFromCStrParts(ptr %0, ptr nonnull %8, i32 %1)
  ret void
}

declare void @TVMFFIErrorSetRaisedFromCStrParts(ptr, ptr, i32) local_unnamed_addr

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare void @llvm.dbg.value(metadata, metadata, metadata) #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare void @llvm.dbg.declare(metadata, metadata, metadata) #2

; Function Attrs: noinline
define internal fastcc void @__tvm_set_raised_12(ptr %0, i32 %1, ptr %2, ptr %3, ptr %4, ptr %5, ptr %6, ptr %7, ptr %8) unnamed_addr #1 {
entry:
  %9 = alloca [12 x ptr], align 8
  store ptr %2, ptr %9, align 8
  %10 = getelementptr inbounds [12 x ptr], ptr %9, i64 0, i64 1
  store ptr %3, ptr %10, align 8
  %11 = getelementptr inbounds [12 x ptr], ptr %9, i64 0, i64 2
  store ptr %4, ptr %11, align 8
  %12 = getelementptr inbounds [12 x ptr], ptr %9, i64 0, i64 3
  store ptr %5, ptr %12, align 8
  %13 = getelementptr inbounds [12 x ptr], ptr %9, i64 0, i64 4
  store ptr @.str.4, ptr %13, align 8
  %14 = getelementptr inbounds [12 x ptr], ptr %9, i64 0, i64 5
  store ptr %6, ptr %14, align 8
  %15 = getelementptr inbounds [12 x ptr], ptr %9, i64 0, i64 6
  store ptr %7, ptr %15, align 8
  %16 = getelementptr inbounds [12 x ptr], ptr %9, i64 0, i64 7
  store ptr %8, ptr %16, align 8
  %17 = getelementptr inbounds [12 x ptr], ptr %9, i64 0, i64 8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(32) %17, i8 0, i64 32, i1 false)
  call void @TVMFFIErrorSetRaisedFromCStrParts(ptr %0, ptr nonnull %9, i32 %1)
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: write)
declare void @llvm.assume(i1 noundef) #3

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: readwrite, inaccessiblemem: write)
define internal fastcc void @add_compute_(ptr noalias align 64 %a1, ptr noalias align 64 %b1, ptr noalias align 64 %T_add) unnamed_addr #4 !dbg !125 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %a1, metadata !129, metadata !DIExpression()), !dbg !132
  tail call void @llvm.dbg.value(metadata ptr %b1, metadata !130, metadata !DIExpression()), !dbg !132
  tail call void @llvm.dbg.value(metadata ptr %T_add, metadata !131, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.declare(metadata ptr %a1, metadata !133, metadata !DIExpression()), !dbg !132
  call void @llvm.assume(i1 true) [ "align"(ptr %a1, i64 64) ], !dbg !132
  call void @llvm.dbg.declare(metadata ptr %b1, metadata !134, metadata !DIExpression()), !dbg !132
  call void @llvm.assume(i1 true) [ "align"(ptr %b1, i64 64) ], !dbg !132
  call void @llvm.dbg.declare(metadata ptr %T_add, metadata !135, metadata !DIExpression()), !dbg !132
  call void @llvm.assume(i1 true) [ "align"(ptr %T_add, i64 64) ], !dbg !132
  call void @llvm.dbg.value(metadata i32 0, metadata !136, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 0, metadata !136, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i32 0, metadata !137, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 0, metadata !137, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 0, metadata !138, metadata !DIExpression()), !dbg !132
  %0 = load float, ptr %b1, align 64, !dbg !132, !tbaa !139
  call void @llvm.dbg.value(metadata i64 1, metadata !137, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 1, metadata !137, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 1, metadata !138, metadata !DIExpression()), !dbg !132
  %1 = getelementptr inbounds float, ptr %b1, i64 1, !dbg !132
  call void @llvm.dbg.value(metadata i64 2, metadata !137, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 2, metadata !137, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 2, metadata !138, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 3, metadata !137, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 1, metadata !136, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 1, metadata !136, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i32 0, metadata !137, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 0, metadata !137, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 3, metadata !138, metadata !DIExpression()), !dbg !132
  %2 = load <4 x float>, ptr %a1, align 64, !dbg !132, !tbaa !142
  %3 = insertelement <4 x float> poison, float %0, i64 0, !dbg !132
  call void @llvm.dbg.value(metadata i64 1, metadata !137, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 1, metadata !137, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 4, metadata !138, metadata !DIExpression()), !dbg !132
  %4 = getelementptr inbounds float, ptr %a1, i64 4, !dbg !132
  %5 = getelementptr inbounds float, ptr %T_add, i64 4, !dbg !132
  call void @llvm.dbg.value(metadata i64 2, metadata !137, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 2, metadata !137, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 5, metadata !138, metadata !DIExpression()), !dbg !132
  %6 = load <2 x float>, ptr %1, align 4, !dbg !132, !tbaa !139
  %7 = shufflevector <2 x float> %6, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>, !dbg !132
  %8 = shufflevector <4 x float> %3, <4 x float> %7, <4 x i32> <i32 0, i32 4, i32 5, i32 poison>, !dbg !132
  %9 = shufflevector <4 x float> %8, <4 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 0>, !dbg !132
  %10 = fadd <4 x float> %9, %2, !dbg !132
  store <4 x float> %10, ptr %T_add, align 64, !dbg !132, !tbaa !144
  %11 = load <2 x float>, ptr %4, align 16, !dbg !132, !tbaa !142
  %12 = fadd <2 x float> %6, %11, !dbg !132
  store <2 x float> %12, ptr %5, align 16, !dbg !132, !tbaa !144
  call void @llvm.dbg.value(metadata i64 3, metadata !137, metadata !DIExpression()), !dbg !132
  call void @llvm.dbg.value(metadata i64 2, metadata !136, metadata !DIExpression()), !dbg !132
  ret void, !dbg !132
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: readwrite, inaccessiblemem: write)
define internal fastcc void @add1_compute_(ptr noalias align 64 %a2, ptr noalias align 64 %b2, ptr noalias align 64 %T_add) unnamed_addr #4 !dbg !146 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %a2, metadata !148, metadata !DIExpression()), !dbg !151
  tail call void @llvm.dbg.value(metadata ptr %b2, metadata !149, metadata !DIExpression()), !dbg !151
  tail call void @llvm.dbg.value(metadata ptr %T_add, metadata !150, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.declare(metadata ptr %a2, metadata !152, metadata !DIExpression()), !dbg !151
  call void @llvm.assume(i1 true) [ "align"(ptr %a2, i64 64) ], !dbg !151
  call void @llvm.dbg.declare(metadata ptr %b2, metadata !153, metadata !DIExpression()), !dbg !151
  call void @llvm.assume(i1 true) [ "align"(ptr %b2, i64 64) ], !dbg !151
  call void @llvm.dbg.declare(metadata ptr %T_add, metadata !154, metadata !DIExpression()), !dbg !151
  call void @llvm.assume(i1 true) [ "align"(ptr %T_add, i64 64) ], !dbg !151
  call void @llvm.dbg.value(metadata i32 0, metadata !155, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 0, metadata !155, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i32 0, metadata !156, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 0, metadata !156, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 0, metadata !157, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 1, metadata !156, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 1, metadata !156, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 1, metadata !157, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 2, metadata !156, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 1, metadata !155, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 1, metadata !155, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i32 0, metadata !156, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 0, metadata !156, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 2, metadata !157, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 1, metadata !156, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 1, metadata !156, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 3, metadata !157, metadata !DIExpression()), !dbg !151
  %0 = load <2 x float>, ptr %b2, align 64, !dbg !151, !tbaa !158
  %1 = shufflevector <2 x float> %0, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 0, i32 1>, !dbg !151
  %2 = load <4 x float>, ptr %a2, align 64, !dbg !151, !tbaa !160
  %3 = fadd <4 x float> %1, %2, !dbg !151
  store <4 x float> %3, ptr %T_add, align 64, !dbg !151, !tbaa !162
  call void @llvm.dbg.value(metadata i64 2, metadata !156, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.value(metadata i64 2, metadata !155, metadata !DIExpression()), !dbg !151
  ret void, !dbg !151
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: readwrite, inaccessiblemem: write)
define internal fastcc void @matmul_compute_(ptr noalias align 64 %x, ptr noalias align 64 %w1, ptr noalias align 64 %matmul) unnamed_addr #4 !dbg !164 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %x, metadata !166, metadata !DIExpression()), !dbg !169
  tail call void @llvm.dbg.value(metadata ptr %w1, metadata !167, metadata !DIExpression()), !dbg !169
  tail call void @llvm.dbg.value(metadata ptr %matmul, metadata !168, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.declare(metadata ptr %x, metadata !170, metadata !DIExpression()), !dbg !169
  call void @llvm.assume(i1 true) [ "align"(ptr %x, i64 64) ], !dbg !169
  call void @llvm.dbg.declare(metadata ptr %w1, metadata !171, metadata !DIExpression()), !dbg !169
  call void @llvm.assume(i1 true) [ "align"(ptr %w1, i64 64) ], !dbg !169
  call void @llvm.dbg.declare(metadata ptr %matmul, metadata !172, metadata !DIExpression()), !dbg !169
  call void @llvm.assume(i1 true) [ "align"(ptr %matmul, i64 64) ], !dbg !169
  call void @llvm.dbg.value(metadata i32 0, metadata !173, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 0, metadata !173, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i32 0, metadata !174, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 0, metadata !174, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i32 0, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 0, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 0, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 0, metadata !176, metadata !DIExpression()), !dbg !169
  %0 = load float, ptr %x, align 64, !dbg !169, !tbaa !177
  %1 = load float, ptr %w1, align 64, !dbg !169, !tbaa !179
  call void @llvm.dbg.value(metadata i64 1, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 0, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 0, metadata !176, metadata !DIExpression()), !dbg !169
  %2 = getelementptr inbounds float, ptr %x, i64 1, !dbg !169
  %3 = load float, ptr %2, align 4, !dbg !169, !tbaa !177
  %4 = getelementptr inbounds float, ptr %w1, i64 3, !dbg !169
  %5 = load float, ptr %4, align 4, !dbg !169, !tbaa !179
  call void @llvm.dbg.value(metadata i64 2, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !174, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !174, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i32 0, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 0, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !176, metadata !DIExpression()), !dbg !169
  %6 = getelementptr inbounds float, ptr %w1, i64 1, !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !176, metadata !DIExpression()), !dbg !169
  %7 = getelementptr inbounds float, ptr %w1, i64 4, !dbg !169
  call void @llvm.dbg.value(metadata i64 2, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 2, metadata !174, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 2, metadata !174, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i32 0, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 0, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 2, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 2, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 2, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 2, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 2, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 3, metadata !174, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !173, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !173, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i32 0, metadata !174, metadata !DIExpression()), !dbg !169
  %8 = getelementptr inbounds float, ptr %x, i64 2, !dbg !169
  call void @llvm.dbg.value(metadata i64 0, metadata !174, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i32 0, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 0, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 3, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 3, metadata !176, metadata !DIExpression()), !dbg !169
  %9 = load float, ptr %8, align 8, !dbg !169, !tbaa !177
  call void @llvm.dbg.value(metadata i64 1, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 3, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 3, metadata !176, metadata !DIExpression()), !dbg !169
  %10 = getelementptr inbounds float, ptr %x, i64 3, !dbg !169
  %11 = load float, ptr %10, align 4, !dbg !169, !tbaa !177
  %12 = insertelement <4 x float> poison, float %0, i64 0, !dbg !169
  %13 = insertelement <4 x float> %12, float %9, i64 1, !dbg !169
  %14 = shufflevector <4 x float> %13, <4 x float> poison, <4 x i32> <i32 0, i32 0, i32 0, i32 1>, !dbg !169
  %15 = insertelement <4 x float> poison, float %1, i64 0, !dbg !169
  call void @llvm.dbg.value(metadata i64 2, metadata !175, metadata !DIExpression()), !dbg !169
  %16 = insertelement <4 x float> poison, float %3, i64 0, !dbg !169
  %17 = insertelement <4 x float> %16, float %11, i64 1, !dbg !169
  %18 = shufflevector <4 x float> %17, <4 x float> poison, <4 x i32> <i32 0, i32 0, i32 0, i32 1>, !dbg !169
  %19 = insertelement <4 x float> poison, float %5, i64 0, !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !174, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !174, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i32 0, metadata !175, metadata !DIExpression()), !dbg !169
  %20 = getelementptr inbounds float, ptr %matmul, i64 4
  call void @llvm.dbg.value(metadata i64 0, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 4, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 4, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 4, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 4, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 2, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 2, metadata !174, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 2, metadata !174, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i32 0, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 0, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 5, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 5, metadata !176, metadata !DIExpression()), !dbg !169
  %21 = load <2 x float>, ptr %6, align 4, !dbg !169, !tbaa !179
  %22 = load <2 x float>, ptr %7, align 16, !dbg !169, !tbaa !179
  %23 = shufflevector <2 x float> %21, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>, !dbg !169
  %24 = shufflevector <4 x float> %15, <4 x float> %23, <4 x i32> <i32 0, i32 4, i32 5, i32 poison>, !dbg !169
  %25 = shufflevector <4 x float> %24, <4 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 0>, !dbg !169
  %26 = tail call <4 x float> @llvm.fmuladd.v4f32(<4 x float> %14, <4 x float> %25, <4 x float> zeroinitializer), !dbg !169
  %27 = shufflevector <2 x float> %22, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>, !dbg !169
  %28 = shufflevector <4 x float> %19, <4 x float> %27, <4 x i32> <i32 0, i32 4, i32 5, i32 poison>, !dbg !169
  %29 = shufflevector <4 x float> %28, <4 x float> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 0>, !dbg !169
  %30 = tail call <4 x float> @llvm.fmuladd.v4f32(<4 x float> %18, <4 x float> %29, <4 x float> %26), !dbg !169
  store <4 x float> %30, ptr %matmul, align 64, !dbg !169, !tbaa !181
  call void @llvm.dbg.value(metadata i64 1, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 1, metadata !175, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 5, metadata !176, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 5, metadata !176, metadata !DIExpression()), !dbg !169
  %31 = insertelement <2 x float> poison, float %9, i64 0, !dbg !169
  %32 = shufflevector <2 x float> %31, <2 x float> poison, <2 x i32> zeroinitializer, !dbg !169
  %33 = tail call <2 x float> @llvm.fmuladd.v2f32(<2 x float> %32, <2 x float> %21, <2 x float> zeroinitializer), !dbg !169
  call void @llvm.dbg.value(metadata i64 2, metadata !175, metadata !DIExpression()), !dbg !169
  %34 = insertelement <2 x float> poison, float %11, i64 0, !dbg !169
  %35 = shufflevector <2 x float> %34, <2 x float> poison, <2 x i32> zeroinitializer, !dbg !169
  %36 = tail call <2 x float> @llvm.fmuladd.v2f32(<2 x float> %35, <2 x float> %22, <2 x float> %33), !dbg !169
  store <2 x float> %36, ptr %20, align 16, !dbg !169, !tbaa !181
  call void @llvm.dbg.value(metadata i64 3, metadata !174, metadata !DIExpression()), !dbg !169
  call void @llvm.dbg.value(metadata i64 2, metadata !173, metadata !DIExpression()), !dbg !169
  ret void, !dbg !169
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: readwrite, inaccessiblemem: write)
define internal fastcc void @matmul1_compute_(ptr noalias align 64 %h, ptr noalias align 64 %w2, ptr noalias align 64 %matmul) unnamed_addr #4 !dbg !183 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %h, metadata !185, metadata !DIExpression()), !dbg !188
  tail call void @llvm.dbg.value(metadata ptr %w2, metadata !186, metadata !DIExpression()), !dbg !188
  tail call void @llvm.dbg.value(metadata ptr %matmul, metadata !187, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.declare(metadata ptr %h, metadata !189, metadata !DIExpression()), !dbg !188
  call void @llvm.assume(i1 true) [ "align"(ptr %h, i64 64) ], !dbg !188
  call void @llvm.dbg.declare(metadata ptr %w2, metadata !190, metadata !DIExpression()), !dbg !188
  call void @llvm.assume(i1 true) [ "align"(ptr %w2, i64 64) ], !dbg !188
  call void @llvm.dbg.declare(metadata ptr %matmul, metadata !191, metadata !DIExpression()), !dbg !188
  call void @llvm.assume(i1 true) [ "align"(ptr %matmul, i64 64) ], !dbg !188
  call void @llvm.dbg.value(metadata i32 0, metadata !192, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 0, metadata !192, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i32 0, metadata !193, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 0, metadata !193, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i32 0, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 0, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 0, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 0, metadata !195, metadata !DIExpression()), !dbg !188
  %0 = load float, ptr %h, align 64, !dbg !188, !tbaa !196
  call void @llvm.dbg.value(metadata i64 1, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 0, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 0, metadata !195, metadata !DIExpression()), !dbg !188
  %1 = getelementptr inbounds float, ptr %h, i64 1, !dbg !188
  %2 = load float, ptr %1, align 4, !dbg !188, !tbaa !196
  %3 = getelementptr inbounds float, ptr %w2, i64 2, !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 0, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 0, metadata !195, metadata !DIExpression()), !dbg !188
  %4 = getelementptr inbounds float, ptr %h, i64 2, !dbg !188
  %5 = load float, ptr %4, align 8, !dbg !188, !tbaa !196
  %6 = getelementptr inbounds float, ptr %w2, i64 4, !dbg !188
  call void @llvm.dbg.value(metadata i64 3, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !193, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !193, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i32 0, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 0, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 3, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !193, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !192, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !192, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i32 0, metadata !193, metadata !DIExpression()), !dbg !188
  %7 = getelementptr inbounds float, ptr %h, i64 3, !dbg !188
  call void @llvm.dbg.value(metadata i64 0, metadata !193, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i32 0, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 0, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !195, metadata !DIExpression()), !dbg !188
  %8 = load float, ptr %7, align 4, !dbg !188, !tbaa !196
  call void @llvm.dbg.value(metadata i64 1, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !195, metadata !DIExpression()), !dbg !188
  %9 = getelementptr inbounds float, ptr %h, i64 4, !dbg !188
  %10 = load float, ptr %9, align 16, !dbg !188, !tbaa !196
  call void @llvm.dbg.value(metadata i64 2, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !195, metadata !DIExpression()), !dbg !188
  %11 = getelementptr inbounds float, ptr %h, i64 5, !dbg !188
  %12 = load float, ptr %11, align 4, !dbg !188, !tbaa !196
  call void @llvm.dbg.value(metadata i64 3, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !193, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !193, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i32 0, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 0, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 3, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 3, metadata !195, metadata !DIExpression()), !dbg !188
  %13 = load <2 x float>, ptr %w2, align 64, !dbg !188, !tbaa !198
  %14 = shufflevector <2 x float> %13, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 0, i32 1>, !dbg !188
  %15 = load <2 x float>, ptr %3, align 8, !dbg !188, !tbaa !198
  %16 = shufflevector <2 x float> %15, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 0, i32 1>, !dbg !188
  %17 = load <2 x float>, ptr %6, align 16, !dbg !188, !tbaa !198
  %18 = shufflevector <2 x float> %17, <2 x float> poison, <4 x i32> <i32 0, i32 1, i32 0, i32 1>, !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 1, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 3, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 3, metadata !195, metadata !DIExpression()), !dbg !188
  %19 = insertelement <4 x float> poison, float %0, i64 0, !dbg !188
  %20 = insertelement <4 x float> %19, float %8, i64 1, !dbg !188
  %21 = shufflevector <4 x float> %20, <4 x float> poison, <4 x i32> <i32 0, i32 0, i32 1, i32 1>, !dbg !188
  %22 = tail call <4 x float> @llvm.fmuladd.v4f32(<4 x float> %21, <4 x float> %14, <4 x float> zeroinitializer), !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !194, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 3, metadata !195, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 3, metadata !195, metadata !DIExpression()), !dbg !188
  %23 = insertelement <4 x float> poison, float %2, i64 0, !dbg !188
  %24 = insertelement <4 x float> %23, float %10, i64 1, !dbg !188
  %25 = shufflevector <4 x float> %24, <4 x float> poison, <4 x i32> <i32 0, i32 0, i32 1, i32 1>, !dbg !188
  %26 = tail call <4 x float> @llvm.fmuladd.v4f32(<4 x float> %25, <4 x float> %16, <4 x float> %22), !dbg !188
  call void @llvm.dbg.value(metadata i64 3, metadata !194, metadata !DIExpression()), !dbg !188
  %27 = insertelement <4 x float> poison, float %5, i64 0, !dbg !188
  %28 = insertelement <4 x float> %27, float %12, i64 1, !dbg !188
  %29 = shufflevector <4 x float> %28, <4 x float> poison, <4 x i32> <i32 0, i32 0, i32 1, i32 1>, !dbg !188
  %30 = tail call <4 x float> @llvm.fmuladd.v4f32(<4 x float> %29, <4 x float> %18, <4 x float> %26), !dbg !188
  store <4 x float> %30, ptr %matmul, align 64, !dbg !188, !tbaa !200
  call void @llvm.dbg.value(metadata i64 2, metadata !193, metadata !DIExpression()), !dbg !188
  call void @llvm.dbg.value(metadata i64 2, metadata !192, metadata !DIExpression()), !dbg !188
  ret void, !dbg !188
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: readwrite, inaccessiblemem: write)
define internal fastcc void @relu_compute_(ptr noalias align 64 %z1, ptr noalias align 64 %compute) unnamed_addr #4 !dbg !202 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %z1, metadata !206, metadata !DIExpression()), !dbg !208
  tail call void @llvm.dbg.value(metadata ptr %compute, metadata !207, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.declare(metadata ptr %z1, metadata !209, metadata !DIExpression()), !dbg !208
  call void @llvm.assume(i1 true) [ "align"(ptr %z1, i64 64) ], !dbg !208
  call void @llvm.dbg.declare(metadata ptr %compute, metadata !210, metadata !DIExpression()), !dbg !208
  call void @llvm.assume(i1 true) [ "align"(ptr %compute, i64 64) ], !dbg !208
  call void @llvm.dbg.value(metadata i32 0, metadata !211, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 0, metadata !211, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i32 0, metadata !212, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 0, metadata !212, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 0, metadata !213, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 1, metadata !212, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 1, metadata !212, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 1, metadata !213, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 2, metadata !212, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 2, metadata !212, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 2, metadata !213, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 3, metadata !212, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 1, metadata !211, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 1, metadata !211, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i32 0, metadata !212, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 0, metadata !212, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 3, metadata !213, metadata !DIExpression()), !dbg !208
  %0 = load <4 x float>, ptr %z1, align 64, !dbg !208, !tbaa !214
  %1 = fcmp ogt <4 x float> %0, zeroinitializer, !dbg !208
  %2 = select <4 x i1> %1, <4 x float> %0, <4 x float> zeroinitializer, !dbg !208
  store <4 x float> %2, ptr %compute, align 64, !dbg !208, !tbaa !216
  call void @llvm.dbg.value(metadata i64 1, metadata !212, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 1, metadata !212, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 4, metadata !213, metadata !DIExpression()), !dbg !208
  %3 = getelementptr inbounds float, ptr %z1, i64 4, !dbg !208
  %4 = getelementptr inbounds float, ptr %compute, i64 4, !dbg !208
  call void @llvm.dbg.value(metadata i64 2, metadata !212, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 2, metadata !212, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 5, metadata !213, metadata !DIExpression()), !dbg !208
  %5 = load <2 x float>, ptr %3, align 16, !dbg !208, !tbaa !214
  %6 = fcmp ogt <2 x float> %5, zeroinitializer, !dbg !208
  %7 = select <2 x i1> %6, <2 x float> %5, <2 x float> zeroinitializer, !dbg !208
  store <2 x float> %7, ptr %4, align 16, !dbg !208, !tbaa !216
  call void @llvm.dbg.value(metadata i64 3, metadata !212, metadata !DIExpression()), !dbg !208
  call void @llvm.dbg.value(metadata i64 2, metadata !211, metadata !DIExpression()), !dbg !208
  ret void, !dbg !208
}

; Function Attrs: nofree nosync nounwind memory(none)
define weak dso_local half @__truncsfhf2(float %a0) local_unnamed_addr #5 section ".text.tvm.fp16.conv" {
b0:
  %v0 = bitcast float %a0 to i32
  %0 = tail call float @llvm.fabs.f32(float %a0)
  %v1 = bitcast float %0 to i32
  %v2 = add nsw i32 %v1, -947912704
  %v3 = add nsw i32 %v1, -1199570944
  %v4 = icmp ult i32 %v2, %v3
  br i1 %v4, label %b1, label %b5

b1:                                               ; preds = %b0
  %v5 = lshr i32 %v0, 13
  %v6 = and i32 %v5, 65535
  %v7 = add nuw nsw i32 %v6, -114688
  %v8 = and i32 %v0, 8191
  %v9 = icmp ugt i32 %v8, 4096
  br i1 %v9, label %b2, label %b3

b2:                                               ; preds = %b1
  %v10 = add nuw nsw i32 %v6, -114687
  br label %b13

b3:                                               ; preds = %b1
  %v11 = icmp eq i32 %v8, 4096
  br i1 %v11, label %b4, label %b13

b4:                                               ; preds = %b3
  %v12 = and i32 %v7, 65535
  %v13 = and i32 %v5, 1
  %v14 = add nuw nsw i32 %v12, %v13
  br label %b13

b5:                                               ; preds = %b0
  %v15 = icmp ugt i32 %v1, 2139095040
  br i1 %v15, label %b6, label %b7

b6:                                               ; preds = %b5
  %v16 = lshr i32 %v0, 13
  %v17 = and i32 %v16, 511
  %v18 = or disjoint i32 %v17, 32256
  br label %b13

b7:                                               ; preds = %b5
  %v19 = icmp ugt i32 %v1, 1199570943
  br i1 %v19, label %b13, label %b8

b8:                                               ; preds = %b7
  %v20 = icmp ult i32 %v1, 754974720
  br i1 %v20, label %b13, label %b9

b9:                                               ; preds = %b8
  %v21 = lshr i32 %v1, 23
  %v22 = sub nsw i32 113, %v21
  %v23 = and i32 %v0, 8388607
  %v24 = or disjoint i32 %v23, 8388608
  %v25 = add nsw i32 %v21, -81
  %v26 = shl i32 %v24, %v25
  %v27 = icmp ne i32 %v26, 0
  %v28 = lshr i32 %v24, %v22
  %v29 = zext i1 %v27 to i32
  %v30 = lshr i32 %v28, 13
  %v31 = and i32 %v28, 8191
  %v32 = or i32 %v31, %v29
  %v33 = icmp ugt i32 %v32, 4096
  br i1 %v33, label %b10, label %b11

b10:                                              ; preds = %b9
  %v34 = add nuw nsw i32 %v30, 1
  br label %b13

b11:                                              ; preds = %b9
  %v35 = icmp eq i32 %v32, 4096
  br i1 %v35, label %b12, label %b13

b12:                                              ; preds = %b11
  %v36 = and i32 %v30, 1
  %v37 = add nuw nsw i32 %v36, %v30
  br label %b13

b13:                                              ; preds = %b12, %b11, %b10, %b8, %b7, %b6, %b4, %b3, %b2
  %v38 = phi i32 [ %v18, %b6 ], [ %v10, %b2 ], [ %v14, %b4 ], [ %v7, %b3 ], [ 31744, %b7 ], [ 0, %b8 ], [ %v34, %b10 ], [ %v37, %b12 ], [ %v30, %b11 ]
  %v39 = lshr i32 %v0, 16
  %v40 = and i32 %v39, 32768
  %v41 = or i32 %v38, %v40
  %vlast = trunc i32 %v41 to i16
  %vres = bitcast i16 %vlast to half
  ret half %vres
}

; Function Attrs: nofree nosync nounwind memory(none)
define weak dso_local float @__extendhfsf2(half %a0) local_unnamed_addr #5 section ".text.tvm.fp16.conv" {
b0:
  %0 = tail call half @llvm.fabs.f16(half %a0)
  %v1 = bitcast half %0 to i16
  %v2 = zext nneg i16 %v1 to i32
  %v3 = add nsw i16 %v1, -1024
  %v4 = icmp ult i16 %v3, 30720
  br i1 %v4, label %b1, label %b2

b1:                                               ; preds = %b0
  %v5 = shl nuw nsw i32 %v2, 13
  %v6 = add nuw nsw i32 %v5, 939524096
  br label %b6

b2:                                               ; preds = %b0
  %v7 = icmp ugt i16 %v1, 31743
  br i1 %v7, label %b3, label %b4

b3:                                               ; preds = %b2
  %v8 = shl nuw nsw i32 %v2, 13
  %v9 = or i32 %v8, 2139095040
  br label %b6

b4:                                               ; preds = %b2
  %v10 = icmp eq i16 %v1, 0
  br i1 %v10, label %b6, label %b5

b5:                                               ; preds = %b4
  %v11 = icmp ult i16 %v1, 256
  %v12 = lshr i32 %v2, 8
  %v13 = select i1 %v11, i32 %v2, i32 %v12
  %v14 = select i1 %v11, i32 32, i32 24
  %v15 = icmp ult i32 %v13, 16
  %v16 = lshr i32 %v13, 4
  %v17 = add nsw i32 %v14, -4
  %v18 = select i1 %v15, i32 %v13, i32 %v16
  %v19 = select i1 %v15, i32 %v14, i32 %v17
  %v20 = icmp ult i32 %v18, 4
  %v21 = lshr i32 %v18, 2
  %v22 = add nsw i32 %v19, -2
  %v23 = select i1 %v20, i32 %v18, i32 %v21
  %v24 = select i1 %v20, i32 %v19, i32 %v22
  %v25 = icmp ult i32 %v23, 2
  %v26 = sub nsw i32 0, %v23
  %v27 = select i1 %v25, i32 %v26, i32 -2
  %v28 = add nsw i32 %v27, %v24
  %v29 = add nsw i32 %v28, -8
  %v30 = shl i32 %v2, %v29
  %v31 = xor i32 %v30, 8388608
  %v32 = shl i32 %v28, 23
  %v33 = sub i32 1124073472, %v32
  %v34 = or i32 %v31, %v33
  br label %b6

b6:                                               ; preds = %b5, %b4, %b3, %b1
  %v35 = phi i32 [ %v6, %b1 ], [ %v9, %b3 ], [ %v34, %b5 ], [ 0, %b4 ]
  %vinp = bitcast half %a0 to i16
  %v36 = and i16 %vinp, -32768
  %v37 = zext i16 %v36 to i32
  %v38 = shl nuw i32 %v37, 16
  %v39 = or i32 %v35, %v38
  %v40 = bitcast i32 %v39 to float
  ret float %v40
}

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.fabs.f32(float) #6

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare half @llvm.fabs.f16(half) #6

; Function Attrs: nocallback nofree nounwind willreturn memory(argmem: write)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #7

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare <4 x float> @llvm.fmuladd.v4f32(<4 x float>, <4 x float>, <4 x float>) #6

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare <2 x float> @llvm.fmuladd.v2f32(<2 x float>, <2 x float>, <2 x float>) #6

attributes #0 = { "target-cpu"="generic" }
attributes #1 = { noinline }
attributes #2 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #3 = { mustprogress nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: write) }
attributes #4 = { mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: readwrite, inaccessiblemem: write) "target-cpu"="generic" }
attributes #5 = { nofree nosync nounwind memory(none) "target-cpu"="generic" "target-features" }
attributes #6 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #7 = { nocallback nofree nounwind willreturn memory(argmem: write) }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "TVM", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "IRModule.CodeGenLLVM", directory: ".")
!2 = !{i32 2, !"tvm_target", !"{\22kind\22:\22llvm\22,\22mtriple\22:\22x86_64-conda-linux-gnu\22}"}
!3 = !{i32 4, !"Debug Info Version", i32 3}
!4 = !{i32 4, !"Dwarf Version", i32 4}
!5 = distinct !DISubprogram(name: "__tvm_ffi_add", scope: !1, file: !1, type: !6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !10)
!6 = !DISubroutineType(types: !7)
!7 = !{!8, !9, !9, !8, !9}
!8 = !DIBasicType(name: "int32", size: 32, encoding: DW_ATE_signed)
!9 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: null)
!10 = !{!11, !12, !13, !14}
!11 = !DILocalVariable(name: "self_handle", arg: 1, scope: !5, file: !1, type: !9)
!12 = !DILocalVariable(name: "args", arg: 2, scope: !5, file: !1, type: !9)
!13 = !DILocalVariable(name: "num_args", arg: 3, scope: !5, file: !1, type: !8)
!14 = !DILocalVariable(name: "result", arg: 4, scope: !5, file: !1, type: !9)
!15 = !DILocation(line: 0, scope: !5)
!16 = !{!"branch_weights", i32 1048576, i32 1}
!17 = !{!"branch_weights", i32 1, i32 1048576}
!18 = !DILocalVariable(name: "a1.type_index", scope: !5, file: !1, type: !8)
!19 = !DILocalVariable(name: "a1.handle", scope: !5, file: !1, type: !9)
!20 = !DILocalVariable(name: "b1.type_index", scope: !5, file: !1, type: !8)
!21 = !DILocalVariable(name: "b1.handle", scope: !5, file: !1, type: !9)
!22 = !DILocalVariable(name: "T_add.type_index", scope: !5, file: !1, type: !8)
!23 = !DILocalVariable(name: "T_add.handle", scope: !5, file: !1, type: !9)
!24 = !DILocalVariable(name: "add.a1_shape", scope: !5, file: !1, type: !25)
!25 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !26)
!26 = !DIBasicType(name: "int64", size: 64, encoding: DW_ATE_signed)
!27 = !DILocalVariable(name: "add.a1_strides", scope: !5, file: !1, type: !25)
!28 = !DILocalVariable(name: "dev_id", scope: !5, file: !1, type: !8)
!29 = !DILocalVariable(name: "add.b1_shape", scope: !5, file: !1, type: !25)
!30 = !DILocalVariable(name: "add.b1_strides", scope: !5, file: !1, type: !25)
!31 = !DILocalVariable(name: "add.T_add_shape", scope: !5, file: !1, type: !25)
!32 = !DILocalVariable(name: "add.T_add_strides", scope: !5, file: !1, type: !25)
!33 = !DILocalVariable(name: "a1", scope: !5, file: !1, type: !34)
!34 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !35)
!35 = !DIBasicType(name: "float32", size: 32, encoding: DW_ATE_float)
!36 = !DILocalVariable(name: "b1", scope: !5, file: !1, type: !34)
!37 = !DILocalVariable(name: "T_add", scope: !5, file: !1, type: !34)
!38 = distinct !DISubprogram(name: "__tvm_ffi_add1", scope: !1, file: !1, type: !6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !39)
!39 = !{!40, !41, !42, !43}
!40 = !DILocalVariable(name: "self_handle", arg: 1, scope: !38, file: !1, type: !9)
!41 = !DILocalVariable(name: "args", arg: 2, scope: !38, file: !1, type: !9)
!42 = !DILocalVariable(name: "num_args", arg: 3, scope: !38, file: !1, type: !8)
!43 = !DILocalVariable(name: "result", arg: 4, scope: !38, file: !1, type: !9)
!44 = !DILocation(line: 0, scope: !38)
!45 = !DILocalVariable(name: "a2.type_index", scope: !38, file: !1, type: !8)
!46 = !DILocalVariable(name: "a2.handle", scope: !38, file: !1, type: !9)
!47 = !DILocalVariable(name: "b2.type_index", scope: !38, file: !1, type: !8)
!48 = !DILocalVariable(name: "b2.handle", scope: !38, file: !1, type: !9)
!49 = !DILocalVariable(name: "T_add.type_index", scope: !38, file: !1, type: !8)
!50 = !DILocalVariable(name: "T_add.handle", scope: !38, file: !1, type: !9)
!51 = !DILocalVariable(name: "add1.a2_shape", scope: !38, file: !1, type: !25)
!52 = !DILocalVariable(name: "add1.a2_strides", scope: !38, file: !1, type: !25)
!53 = !DILocalVariable(name: "dev_id", scope: !38, file: !1, type: !8)
!54 = !DILocalVariable(name: "add1.b2_shape", scope: !38, file: !1, type: !25)
!55 = !DILocalVariable(name: "add1.b2_strides", scope: !38, file: !1, type: !25)
!56 = !DILocalVariable(name: "add1.T_add_shape", scope: !38, file: !1, type: !25)
!57 = !DILocalVariable(name: "add1.T_add_strides", scope: !38, file: !1, type: !25)
!58 = !DILocalVariable(name: "a2", scope: !38, file: !1, type: !34)
!59 = !DILocalVariable(name: "b2", scope: !38, file: !1, type: !34)
!60 = !DILocalVariable(name: "T_add", scope: !38, file: !1, type: !34)
!61 = distinct !DISubprogram(name: "__tvm_ffi_matmul", scope: !1, file: !1, type: !6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !62)
!62 = !{!63, !64, !65, !66}
!63 = !DILocalVariable(name: "self_handle", arg: 1, scope: !61, file: !1, type: !9)
!64 = !DILocalVariable(name: "args", arg: 2, scope: !61, file: !1, type: !9)
!65 = !DILocalVariable(name: "num_args", arg: 3, scope: !61, file: !1, type: !8)
!66 = !DILocalVariable(name: "result", arg: 4, scope: !61, file: !1, type: !9)
!67 = !DILocation(line: 0, scope: !61)
!68 = !DILocalVariable(name: "x.type_index", scope: !61, file: !1, type: !8)
!69 = !DILocalVariable(name: "x.handle", scope: !61, file: !1, type: !9)
!70 = !DILocalVariable(name: "w1.type_index", scope: !61, file: !1, type: !8)
!71 = !DILocalVariable(name: "w1.handle", scope: !61, file: !1, type: !9)
!72 = !DILocalVariable(name: "matmul.type_index", scope: !61, file: !1, type: !8)
!73 = !DILocalVariable(name: "matmul.handle", scope: !61, file: !1, type: !9)
!74 = !DILocalVariable(name: "matmul.x_shape", scope: !61, file: !1, type: !25)
!75 = !DILocalVariable(name: "matmul.x_strides", scope: !61, file: !1, type: !25)
!76 = !DILocalVariable(name: "dev_id", scope: !61, file: !1, type: !8)
!77 = !DILocalVariable(name: "matmul.w1_shape", scope: !61, file: !1, type: !25)
!78 = !DILocalVariable(name: "matmul.w1_strides", scope: !61, file: !1, type: !25)
!79 = !DILocalVariable(name: "matmul.matmul_shape", scope: !61, file: !1, type: !25)
!80 = !DILocalVariable(name: "matmul.matmul_strides", scope: !61, file: !1, type: !25)
!81 = !DILocalVariable(name: "x", scope: !61, file: !1, type: !34)
!82 = !DILocalVariable(name: "w1", scope: !61, file: !1, type: !34)
!83 = !DILocalVariable(name: "matmul", scope: !61, file: !1, type: !34)
!84 = distinct !DISubprogram(name: "__tvm_ffi_matmul1", scope: !1, file: !1, type: !6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !85)
!85 = !{!86, !87, !88, !89}
!86 = !DILocalVariable(name: "self_handle", arg: 1, scope: !84, file: !1, type: !9)
!87 = !DILocalVariable(name: "args", arg: 2, scope: !84, file: !1, type: !9)
!88 = !DILocalVariable(name: "num_args", arg: 3, scope: !84, file: !1, type: !8)
!89 = !DILocalVariable(name: "result", arg: 4, scope: !84, file: !1, type: !9)
!90 = !DILocation(line: 0, scope: !84)
!91 = !DILocalVariable(name: "h.type_index", scope: !84, file: !1, type: !8)
!92 = !DILocalVariable(name: "h.handle", scope: !84, file: !1, type: !9)
!93 = !DILocalVariable(name: "w2.type_index", scope: !84, file: !1, type: !8)
!94 = !DILocalVariable(name: "w2.handle", scope: !84, file: !1, type: !9)
!95 = !DILocalVariable(name: "matmul.type_index", scope: !84, file: !1, type: !8)
!96 = !DILocalVariable(name: "matmul.handle", scope: !84, file: !1, type: !9)
!97 = !DILocalVariable(name: "matmul1.h_shape", scope: !84, file: !1, type: !25)
!98 = !DILocalVariable(name: "matmul1.h_strides", scope: !84, file: !1, type: !25)
!99 = !DILocalVariable(name: "dev_id", scope: !84, file: !1, type: !8)
!100 = !DILocalVariable(name: "matmul1.w2_shape", scope: !84, file: !1, type: !25)
!101 = !DILocalVariable(name: "matmul1.w2_strides", scope: !84, file: !1, type: !25)
!102 = !DILocalVariable(name: "matmul1.matmul_shape", scope: !84, file: !1, type: !25)
!103 = !DILocalVariable(name: "matmul1.matmul_strides", scope: !84, file: !1, type: !25)
!104 = !DILocalVariable(name: "h", scope: !84, file: !1, type: !34)
!105 = !DILocalVariable(name: "w2", scope: !84, file: !1, type: !34)
!106 = !DILocalVariable(name: "matmul", scope: !84, file: !1, type: !34)
!107 = distinct !DISubprogram(name: "__tvm_ffi_relu", scope: !1, file: !1, type: !6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !108)
!108 = !{!109, !110, !111, !112}
!109 = !DILocalVariable(name: "self_handle", arg: 1, scope: !107, file: !1, type: !9)
!110 = !DILocalVariable(name: "args", arg: 2, scope: !107, file: !1, type: !9)
!111 = !DILocalVariable(name: "num_args", arg: 3, scope: !107, file: !1, type: !8)
!112 = !DILocalVariable(name: "result", arg: 4, scope: !107, file: !1, type: !9)
!113 = !DILocation(line: 0, scope: !107)
!114 = !DILocalVariable(name: "z1.type_index", scope: !107, file: !1, type: !8)
!115 = !DILocalVariable(name: "z1.handle", scope: !107, file: !1, type: !9)
!116 = !DILocalVariable(name: "compute.type_index", scope: !107, file: !1, type: !8)
!117 = !DILocalVariable(name: "compute.handle", scope: !107, file: !1, type: !9)
!118 = !DILocalVariable(name: "relu.z1_shape", scope: !107, file: !1, type: !25)
!119 = !DILocalVariable(name: "relu.z1_strides", scope: !107, file: !1, type: !25)
!120 = !DILocalVariable(name: "dev_id", scope: !107, file: !1, type: !8)
!121 = !DILocalVariable(name: "relu.compute_shape", scope: !107, file: !1, type: !25)
!122 = !DILocalVariable(name: "relu.compute_strides", scope: !107, file: !1, type: !25)
!123 = !DILocalVariable(name: "z1", scope: !107, file: !1, type: !34)
!124 = !DILocalVariable(name: "compute", scope: !107, file: !1, type: !34)
!125 = distinct !DISubprogram(name: "add_compute_", scope: !1, file: !1, type: !126, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !128)
!126 = !DISubroutineType(cc: DW_CC_nocall, types: !127)
!127 = !{!8, !34, !34, !34}
!128 = !{!129, !130, !131}
!129 = !DILocalVariable(name: "a1", arg: 1, scope: !125, file: !1, type: !34)
!130 = !DILocalVariable(name: "b1", arg: 2, scope: !125, file: !1, type: !34)
!131 = !DILocalVariable(name: "T_add", arg: 3, scope: !125, file: !1, type: !34)
!132 = !DILocation(line: 0, scope: !125)
!133 = !DILocalVariable(name: "a1", scope: !125, file: !1, type: !34)
!134 = !DILocalVariable(name: "b1", scope: !125, file: !1, type: !34)
!135 = !DILocalVariable(name: "T_add", scope: !125, file: !1, type: !34)
!136 = !DILocalVariable(name: "ax0", scope: !125, file: !1, type: !8)
!137 = !DILocalVariable(name: "ax1", scope: !125, file: !1, type: !8)
!138 = !DILocalVariable(name: "cse_v1", scope: !125, file: !1, type: !8)
!139 = !{!140, !140, i64 0}
!140 = !{!"0x62feaceb1d90", !141, i64 0}
!141 = !{!"tvm-tbaa"}
!142 = !{!143, !143, i64 0}
!143 = !{!"0x62feacec1840", !141, i64 0}
!144 = !{!145, !145, i64 0}
!145 = !{!"0x62feabf7dc10", !141, i64 0}
!146 = distinct !DISubprogram(name: "add1_compute_", scope: !1, file: !1, type: !126, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !147)
!147 = !{!148, !149, !150}
!148 = !DILocalVariable(name: "a2", arg: 1, scope: !146, file: !1, type: !34)
!149 = !DILocalVariable(name: "b2", arg: 2, scope: !146, file: !1, type: !34)
!150 = !DILocalVariable(name: "T_add", arg: 3, scope: !146, file: !1, type: !34)
!151 = !DILocation(line: 0, scope: !146)
!152 = !DILocalVariable(name: "a2", scope: !146, file: !1, type: !34)
!153 = !DILocalVariable(name: "b2", scope: !146, file: !1, type: !34)
!154 = !DILocalVariable(name: "T_add", scope: !146, file: !1, type: !34)
!155 = !DILocalVariable(name: "ax0", scope: !146, file: !1, type: !8)
!156 = !DILocalVariable(name: "ax1", scope: !146, file: !1, type: !8)
!157 = !DILocalVariable(name: "cse_v1", scope: !146, file: !1, type: !8)
!158 = !{!159, !159, i64 0}
!159 = !{!"0x62feacec2f50", !141, i64 0}
!160 = !{!161, !161, i64 0}
!161 = !{!"0x62feacec8c10", !141, i64 0}
!162 = !{!163, !163, i64 0}
!163 = !{!"0x62feacec30d0", !141, i64 0}
!164 = distinct !DISubprogram(name: "matmul_compute_", scope: !1, file: !1, type: !126, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !165)
!165 = !{!166, !167, !168}
!166 = !DILocalVariable(name: "x", arg: 1, scope: !164, file: !1, type: !34)
!167 = !DILocalVariable(name: "w1", arg: 2, scope: !164, file: !1, type: !34)
!168 = !DILocalVariable(name: "matmul", arg: 3, scope: !164, file: !1, type: !34)
!169 = !DILocation(line: 0, scope: !164)
!170 = !DILocalVariable(name: "x", scope: !164, file: !1, type: !34)
!171 = !DILocalVariable(name: "w1", scope: !164, file: !1, type: !34)
!172 = !DILocalVariable(name: "matmul", scope: !164, file: !1, type: !34)
!173 = !DILocalVariable(name: "i0", scope: !164, file: !1, type: !8)
!174 = !DILocalVariable(name: "i1", scope: !164, file: !1, type: !8)
!175 = !DILocalVariable(name: "k", scope: !164, file: !1, type: !8)
!176 = !DILocalVariable(name: "cse_v1", scope: !164, file: !1, type: !8)
!177 = !{!178, !178, i64 0}
!178 = !{!"0x62feacebc9a0", !141, i64 0}
!179 = !{!180, !180, i64 0}
!180 = !{!"0x62feaceb78a0", !141, i64 0}
!181 = !{!182, !182, i64 0}
!182 = !{!"0x62feaceb4a40", !141, i64 0}
!183 = distinct !DISubprogram(name: "matmul1_compute_", scope: !1, file: !1, type: !126, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !184)
!184 = !{!185, !186, !187}
!185 = !DILocalVariable(name: "h", arg: 1, scope: !183, file: !1, type: !34)
!186 = !DILocalVariable(name: "w2", arg: 2, scope: !183, file: !1, type: !34)
!187 = !DILocalVariable(name: "matmul", arg: 3, scope: !183, file: !1, type: !34)
!188 = !DILocation(line: 0, scope: !183)
!189 = !DILocalVariable(name: "h", scope: !183, file: !1, type: !34)
!190 = !DILocalVariable(name: "w2", scope: !183, file: !1, type: !34)
!191 = !DILocalVariable(name: "matmul", scope: !183, file: !1, type: !34)
!192 = !DILocalVariable(name: "i0", scope: !183, file: !1, type: !8)
!193 = !DILocalVariable(name: "i1", scope: !183, file: !1, type: !8)
!194 = !DILocalVariable(name: "k", scope: !183, file: !1, type: !8)
!195 = !DILocalVariable(name: "cse_v1", scope: !183, file: !1, type: !8)
!196 = !{!197, !197, i64 0}
!197 = !{!"0x62feacec2d10", !141, i64 0}
!198 = !{!199, !199, i64 0}
!199 = !{!"0x62feacebbcf0", !141, i64 0}
!200 = !{!201, !201, i64 0}
!201 = !{!"0x62feacec7560", !141, i64 0}
!202 = distinct !DISubprogram(name: "relu_compute_", scope: !1, file: !1, type: !203, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !205)
!203 = !DISubroutineType(cc: DW_CC_nocall, types: !204)
!204 = !{!8, !34, !34}
!205 = !{!206, !207}
!206 = !DILocalVariable(name: "z1", arg: 1, scope: !202, file: !1, type: !34)
!207 = !DILocalVariable(name: "compute", arg: 2, scope: !202, file: !1, type: !34)
!208 = !DILocation(line: 0, scope: !202)
!209 = !DILocalVariable(name: "z1", scope: !202, file: !1, type: !34)
!210 = !DILocalVariable(name: "compute", scope: !202, file: !1, type: !34)
!211 = !DILocalVariable(name: "i0", scope: !202, file: !1, type: !8)
!212 = !DILocalVariable(name: "i1", scope: !202, file: !1, type: !8)
!213 = !DILocalVariable(name: "cse_v1", scope: !202, file: !1, type: !8)
!214 = !{!215, !215, i64 0}
!215 = !{!"0x62feacea27a0", !141, i64 0}
!216 = !{!217, !217, i64 0}
!217 = !{!"0x62feacebbd70", !141, i64 0}
