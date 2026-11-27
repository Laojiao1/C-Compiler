; ModuleID = 'TVMMod'
source_filename = "TVMMod"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-conda-linux-gnu"

%0 = type { i32, i32, double }
%1 = type { ptr, %2, i32, %3, ptr, ptr, i64 }
%2 = type { i32, i32 }
%3 = type { i8, i8, i16 }

@__tvm_ffi__library_ctx = linkonce dllexport local_unnamed_addr global ptr null, align 8
@__TVMFFIFunctionCall = linkonce dllexport local_unnamed_addr global ptr null, align 8
@__TVMFFIEnvModLookupFromImports = linkonce dllexport local_unnamed_addr global ptr null, align 8
@__TVMFFIHandleInitOnce = linkonce dllexport local_unnamed_addr global ptr null, align 8
@.str = private constant [10 x i8] c"TypeError\00", align 1
@.str.1 = private constant [10 x i8] c"Expected \00", align 1
@.str.2 = private constant [2 x i8] c"3\00", align 1
@.str.3 = private constant [11 x i8] c" arguments\00", align 1
@.str.4 = private constant [19 x i8] c" when calling:\0A  `\00", align 1
@.str.5 = private constant [144 x i8] c"add(a1: Tensor([T.int64(37), T.int64(259)], float32), b1: Tensor([T.int64(259)], float32), T_add: Tensor([T.int64(37), T.int64(259)], float32))\00", align 1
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
@.str.21 = private constant [5 x i8] c"cuda\00", align 1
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
@.str.35 = private constant [3 x i8] c"37\00", align 1
@.str.36 = private constant [12 x i8] c"a1.shape[1]\00", align 1
@.str.37 = private constant [4 x i8] c"259\00", align 1
@.str.38 = private constant [15 x i8] c"a1.byte_offset\00", align 1
@.str.39 = private constant [12 x i8] c"b1.shape[0]\00", align 1
@.str.40 = private constant [15 x i8] c"b1.byte_offset\00", align 1
@.str.41 = private constant [15 x i8] c"T_add.shape[0]\00", align 1
@.str.42 = private constant [15 x i8] c"T_add.shape[1]\00", align 1
@.str.43 = private constant [18 x i8] c"T_add.byte_offset\00", align 1
@.tvm_func.__tvm_set_device = internal global ptr null, align 8
@.str.44 = private constant [17 x i8] c"__tvm_set_device\00", align 1
@.tvm_func.add_kernel = internal global ptr null, align 8
@.str.45 = private constant [11 x i8] c"add_kernel\00", align 1
@.str.46 = private constant [142 x i8] c"add1(a2: Tensor([T.int64(37), T.int64(67)], float32), b2: Tensor([T.int64(67)], float32), T_add: Tensor([T.int64(37), T.int64(67)], float32))\00", align 1
@.str.47 = private constant [3 x i8] c"a2\00", align 1
@.str.48 = private constant [3 x i8] c"b2\00", align 1
@.str.49 = private constant [13 x i8] c"b2.device_id\00", align 1
@.str.50 = private constant [13 x i8] c"a2.device_id\00", align 1
@.str.51 = private constant [12 x i8] c"a2.shape[0]\00", align 1
@.str.52 = private constant [12 x i8] c"a2.shape[1]\00", align 1
@.str.53 = private constant [3 x i8] c"67\00", align 1
@.str.54 = private constant [15 x i8] c"a2.byte_offset\00", align 1
@.str.55 = private constant [12 x i8] c"b2.shape[0]\00", align 1
@.str.56 = private constant [15 x i8] c"b2.byte_offset\00", align 1
@.tvm_func.add1_kernel = internal global ptr null, align 8
@.str.57 = private constant [12 x i8] c"add1_kernel\00", align 1
@.str.58 = private constant [161 x i8] c"matmul(x: Tensor([T.int64(37), T.int64(131)], float32), w1: Tensor([T.int64(131), T.int64(259)], float32), matmul: Tensor([T.int64(37), T.int64(259)], float32))\00", align 1
@.str.59 = private constant [2 x i8] c"x\00", align 1
@.str.60 = private constant [3 x i8] c"w1\00", align 1
@.str.61 = private constant [7 x i8] c"matmul\00", align 1
@.str.62 = private constant [13 x i8] c"w1.device_id\00", align 1
@.str.63 = private constant [12 x i8] c"x.device_id\00", align 1
@.str.64 = private constant [17 x i8] c"matmul.device_id\00", align 1
@.str.65 = private constant [11 x i8] c"x.shape[0]\00", align 1
@.str.66 = private constant [11 x i8] c"x.shape[1]\00", align 1
@.str.67 = private constant [4 x i8] c"131\00", align 1
@.str.68 = private constant [14 x i8] c"x.byte_offset\00", align 1
@.str.69 = private constant [12 x i8] c"w1.shape[0]\00", align 1
@.str.70 = private constant [12 x i8] c"w1.shape[1]\00", align 1
@.str.71 = private constant [15 x i8] c"w1.byte_offset\00", align 1
@.str.72 = private constant [16 x i8] c"matmul.shape[0]\00", align 1
@.str.73 = private constant [16 x i8] c"matmul.shape[1]\00", align 1
@.str.74 = private constant [19 x i8] c"matmul.byte_offset\00", align 1
@.tvm_func.matmul_kernel = internal global ptr null, align 8
@.str.75 = private constant [14 x i8] c"matmul_kernel\00", align 1
@.str.76 = private constant [160 x i8] c"matmul1(h: Tensor([T.int64(37), T.int64(259)], float32), w2: Tensor([T.int64(259), T.int64(67)], float32), matmul: Tensor([T.int64(37), T.int64(67)], float32))\00", align 1
@.str.77 = private constant [2 x i8] c"h\00", align 1
@.str.78 = private constant [3 x i8] c"w2\00", align 1
@.str.79 = private constant [13 x i8] c"w2.device_id\00", align 1
@.str.80 = private constant [12 x i8] c"h.device_id\00", align 1
@.str.81 = private constant [11 x i8] c"h.shape[0]\00", align 1
@.str.82 = private constant [11 x i8] c"h.shape[1]\00", align 1
@.str.83 = private constant [14 x i8] c"h.byte_offset\00", align 1
@.str.84 = private constant [12 x i8] c"w2.shape[0]\00", align 1
@.str.85 = private constant [12 x i8] c"w2.shape[1]\00", align 1
@.str.86 = private constant [15 x i8] c"w2.byte_offset\00", align 1
@.tvm_func.matmul1_kernel = internal global ptr null, align 8
@.str.87 = private constant [15 x i8] c"matmul1_kernel\00", align 1
@.str.88 = private constant [110 x i8] c"relu(z1: Tensor([T.int64(37), T.int64(259)], float32), compute: Tensor([T.int64(37), T.int64(259)], float32))\00", align 1
@.str.89 = private constant [3 x i8] c"z1\00", align 1
@.str.90 = private constant [8 x i8] c"compute\00", align 1
@.str.91 = private constant [18 x i8] c"compute.device_id\00", align 1
@.str.92 = private constant [13 x i8] c"z1.device_id\00", align 1
@.str.93 = private constant [12 x i8] c"z1.shape[0]\00", align 1
@.str.94 = private constant [12 x i8] c"z1.shape[1]\00", align 1
@.str.95 = private constant [15 x i8] c"z1.byte_offset\00", align 1
@.str.96 = private constant [17 x i8] c"compute.shape[0]\00", align 1
@.str.97 = private constant [17 x i8] c"compute.shape[1]\00", align 1
@.str.98 = private constant [20 x i8] c"compute.byte_offset\00", align 1
@.tvm_func.relu_kernel = internal global ptr null, align 8
@.str.99 = private constant [12 x i8] c"relu_kernel\00", align 1
@llvm.global_ctors = appending global [0 x { i32, ptr, ptr }] zeroinitializer

define dllexport i32 @__tvm_ffi_add(ptr noalias nocapture readnone %self_handle, ptr noalias readonly %args, i32 %num_args, ptr noalias nocapture readnone %result) local_unnamed_addr #0 !dbg !5 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %self_handle, metadata !11, metadata !DIExpression()), !dbg !15
  tail call void @llvm.dbg.value(metadata ptr %args, metadata !12, metadata !DIExpression()), !dbg !15
  tail call void @llvm.dbg.value(metadata i32 %num_args, metadata !13, metadata !DIExpression()), !dbg !15
  tail call void @llvm.dbg.value(metadata ptr %result, metadata !14, metadata !DIExpression()), !dbg !15
  %stack_ffi_any84 = alloca [6 x %0], align 8, !dbg !15
  call void @llvm.dbg.declare(metadata ptr %stack_ffi_any84, metadata !16, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %stack_ffi_any84, metadata !16, metadata !DIExpression()), !dbg !15
  %0 = icmp eq i32 %num_args, 3, !dbg !15
  br i1 %0, label %assert_end, label %assert_fail, !dbg !15, !prof !17

common.ret:                                       ; preds = %call_end78, %call_end, %assert_end76, %assert_fail75, %assert_fail73, %assert_fail71, %assert_fail69, %assert_fail67, %assert_fail65, %assert_fail63, %assert_fail61, %assert_fail59, %assert_fail57, %assert_fail55, %assert_fail51, %assert_fail49, %assert_fail47, %assert_fail43, %assert_fail41, %assert_fail37, %assert_fail35, %assert_fail33, %assert_fail31, %assert_fail29, %assert_fail27, %assert_fail25, %assert_fail23, %assert_fail21, %assert_fail19, %assert_fail17, %assert_fail15, %assert_fail10, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail10 ], [ -1, %assert_fail15 ], [ -1, %assert_fail17 ], [ -1, %assert_fail19 ], [ -1, %assert_fail21 ], [ -1, %assert_fail23 ], [ -1, %assert_fail25 ], [ -1, %assert_fail27 ], [ -1, %assert_fail29 ], [ -1, %assert_fail31 ], [ -1, %assert_fail33 ], [ -1, %assert_fail35 ], [ -1, %assert_fail37 ], [ -1, %assert_fail41 ], [ -1, %assert_fail43 ], [ -1, %assert_fail47 ], [ -1, %assert_fail49 ], [ -1, %assert_fail51 ], [ -1, %assert_fail55 ], [ -1, %assert_fail57 ], [ -1, %assert_fail59 ], [ -1, %assert_fail61 ], [ -1, %assert_fail63 ], [ -1, %assert_fail65 ], [ -1, %assert_fail67 ], [ -1, %assert_fail69 ], [ -1, %assert_fail71 ], [ -1, %assert_fail73 ], [ -1, %assert_fail75 ], [ %135, %assert_end76 ], [ %138, %call_end ], [ %140, %call_end78 ]
  ret i32 %common.ret.op, !dbg !15

assert_fail:                                      ; preds = %entry
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.1, ptr nonnull @.str.2, ptr nonnull @.str.3, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.6), !dbg !15
  br label %common.ret

assert_end:                                       ; preds = %entry
  %.not = icmp eq ptr %args, null, !dbg !15
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !15, !prof !18

assert_fail1:                                     ; preds = %assert_end
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 4, ptr nonnull @.str.7, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.6, ptr null, ptr null), !dbg !15
  br label %common.ret

assert_end2:                                      ; preds = %assert_end
  %a1.type_index = load i32, ptr %args, align 4, !dbg !15
  call void @llvm.dbg.value(metadata i32 %a1.type_index, metadata !19, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.value(metadata i32 %a1.type_index, metadata !19, metadata !DIExpression()), !dbg !15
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
  call void @llvm.dbg.declare(metadata ptr %a1.handle, metadata !20, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %a1.handle, metadata !20, metadata !DIExpression()), !dbg !15
  %8 = getelementptr inbounds %0, ptr %args, i64 1, i32 0, !dbg !15
  %b1.type_index = load i32, ptr %8, align 4, !dbg !15
  call void @llvm.dbg.value(metadata i32 %b1.type_index, metadata !21, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.value(metadata i32 %b1.type_index, metadata !21, metadata !DIExpression()), !dbg !15
  %b1.type_index.fr = freeze i32 %b1.type_index, !dbg !15
  %9 = icmp sgt i32 %b1.type_index.fr, 63, !dbg !15
  br i1 %9, label %assert_end6, label %switch.early.test81, !dbg !15

switch.early.test81:                              ; preds = %if_end
  switch i32 %b1.type_index.fr, label %assert_fail5 [
    i32 0, label %if_else8
    i32 4, label %if_else8
    i32 7, label %if_else8
  ], !dbg !15

assert_fail5:                                     ; preds = %switch.early.test81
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

if_else8:                                         ; preds = %switch.early.test81, %switch.early.test81, %switch.early.test81, %assert_end6
  %14 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !15
  %15 = load ptr, ptr %14, align 8, !dbg !15
  br label %if_end9, !dbg !15

if_end9:                                          ; preds = %if_else8, %if_then7
  %b1.handle = phi ptr [ %13, %if_then7 ], [ %15, %if_else8 ], !dbg !15
  call void @llvm.dbg.declare(metadata ptr %b1.handle, metadata !22, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %b1.handle, metadata !22, metadata !DIExpression()), !dbg !15
  %16 = getelementptr inbounds %0, ptr %args, i64 2, i32 0, !dbg !15
  %T_add.type_index = load i32, ptr %16, align 4, !dbg !15
  call void @llvm.dbg.value(metadata i32 %T_add.type_index, metadata !23, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.value(metadata i32 %T_add.type_index, metadata !23, metadata !DIExpression()), !dbg !15
  %T_add.type_index.fr = freeze i32 %T_add.type_index, !dbg !15
  %17 = icmp sgt i32 %T_add.type_index.fr, 63, !dbg !15
  br i1 %17, label %assert_end11, label %switch.early.test82, !dbg !15

switch.early.test82:                              ; preds = %if_end9
  switch i32 %T_add.type_index.fr, label %assert_fail10 [
    i32 0, label %if_else13
    i32 4, label %if_else13
    i32 7, label %if_else13
  ], !dbg !15

assert_fail10:                                    ; preds = %switch.early.test82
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

if_else13:                                        ; preds = %switch.early.test82, %switch.early.test82, %switch.early.test82, %assert_end11
  %22 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !15
  %23 = load ptr, ptr %22, align 8, !dbg !15
  br label %if_end14, !dbg !15

if_end14:                                         ; preds = %if_else13, %if_then12
  %T_add.handle = phi ptr [ %21, %if_then12 ], [ %23, %if_else13 ], !dbg !15
  call void @llvm.dbg.declare(metadata ptr %T_add.handle, metadata !24, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %T_add.handle, metadata !24, metadata !DIExpression()), !dbg !15
  %.not85 = icmp eq ptr %a1.handle, null, !dbg !15
  br i1 %.not85, label %assert_fail15, label %assert_end16, !dbg !15, !prof !18

assert_fail15:                                    ; preds = %if_end14
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret

assert_end16:                                     ; preds = %if_end14
  %24 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 2, !dbg !15
  %25 = load i32, ptr %24, align 4, !dbg !15
  %26 = icmp eq i32 %25, 2, !dbg !15
  br i1 %26, label %assert_end18, label %assert_fail17, !dbg !15, !prof !17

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
  br i1 %37, label %assert_end20, label %assert_fail19, !dbg !15, !prof !17

assert_fail19:                                    ; preds = %assert_end18
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.16, ptr nonnull @.str.18, ptr nonnull @.str.9, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !15
  br label %common.ret

assert_end20:                                     ; preds = %assert_end18
  %38 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 4, !dbg !15
  %add.a1_shape = load ptr, ptr %38, align 8, !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.a1_shape, metadata !25, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.a1_shape, metadata !25, metadata !DIExpression()), !dbg !15
  %39 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 5, !dbg !15
  %add.a1_strides = load ptr, ptr %39, align 8, !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.a1_strides, metadata !28, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.a1_strides, metadata !28, metadata !DIExpression()), !dbg !15
  %40 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 1, i32 0, !dbg !15
  %41 = load i32, ptr %40, align 4, !dbg !15
  %42 = icmp eq i32 %41, 2, !dbg !15
  br i1 %42, label %assert_end22, label %assert_fail21, !dbg !15, !prof !17

assert_fail21:                                    ; preds = %assert_end20
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.16, ptr nonnull @.str.20, ptr nonnull @.str.9, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !15
  br label %common.ret

assert_end22:                                     ; preds = %assert_end20
  %43 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 1, i32 1, !dbg !15
  %dev_id = load i32, ptr %43, align 4, !dbg !15
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !29, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !29, metadata !DIExpression()), !dbg !15
  %.not86 = icmp eq ptr %b1.handle, null, !dbg !15
  br i1 %.not86, label %assert_fail23, label %assert_end24, !dbg !15, !prof !18

assert_fail23:                                    ; preds = %assert_end22
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret

assert_end24:                                     ; preds = %assert_end22
  %44 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 2, !dbg !15
  %45 = load i32, ptr %44, align 4, !dbg !15
  %46 = icmp eq i32 %45, 1, !dbg !15
  br i1 %46, label %assert_end26, label %assert_fail25, !dbg !15, !prof !17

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
  br i1 %57, label %assert_end28, label %assert_fail27, !dbg !15, !prof !17

assert_fail27:                                    ; preds = %assert_end26
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.22, ptr nonnull @.str.18, ptr nonnull @.str.12, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !15
  br label %common.ret

assert_end28:                                     ; preds = %assert_end26
  %58 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 4, !dbg !15
  %add.b1_shape = load ptr, ptr %58, align 8, !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.b1_shape, metadata !30, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.b1_shape, metadata !30, metadata !DIExpression()), !dbg !15
  %59 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 5, !dbg !15
  %add.b1_strides = load ptr, ptr %59, align 8, !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.b1_strides, metadata !31, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.b1_strides, metadata !31, metadata !DIExpression()), !dbg !15
  %60 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 1, i32 0, !dbg !15
  %61 = load i32, ptr %60, align 4, !dbg !15
  %62 = icmp eq i32 %61, 2, !dbg !15
  br i1 %62, label %assert_end30, label %assert_fail29, !dbg !15, !prof !17

assert_fail29:                                    ; preds = %assert_end28
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.22, ptr nonnull @.str.20, ptr nonnull @.str.12, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !15
  br label %common.ret

assert_end30:                                     ; preds = %assert_end28
  %.not87 = icmp eq ptr %T_add.handle, null, !dbg !15
  br i1 %.not87, label %assert_fail31, label %assert_end32, !dbg !15, !prof !18

assert_fail31:                                    ; preds = %assert_end30
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !15
  br label %common.ret

assert_end32:                                     ; preds = %assert_end30
  %63 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 2, !dbg !15
  %64 = load i32, ptr %63, align 4, !dbg !15
  %65 = icmp eq i32 %64, 2, !dbg !15
  br i1 %65, label %assert_end34, label %assert_fail33, !dbg !15, !prof !17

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
  br i1 %76, label %assert_end36, label %assert_fail35, !dbg !15, !prof !17

assert_fail35:                                    ; preds = %assert_end34
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.18, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !15
  br label %common.ret

assert_end36:                                     ; preds = %assert_end34
  %77 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 4, !dbg !15
  %add.T_add_shape = load ptr, ptr %77, align 8, !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.T_add_shape, metadata !32, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.T_add_shape, metadata !32, metadata !DIExpression()), !dbg !15
  %78 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 5, !dbg !15
  %add.T_add_strides = load ptr, ptr %78, align 8, !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.T_add_strides, metadata !33, metadata !DIExpression()), !dbg !15
  call void @llvm.dbg.declare(metadata ptr %add.T_add_strides, metadata !33, metadata !DIExpression()), !dbg !15
  %79 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 1, i32 0, !dbg !15
  %80 = load i32, ptr %79, align 4, !dbg !15
  %81 = icmp eq i32 %80, 2, !dbg !15
  br i1 %81, label %assert_end38, label %assert_fail37, !dbg !15, !prof !17

assert_fail37:                                    ; preds = %assert_end36
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.20, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !15
  br label %common.ret

assert_end38:                                     ; preds = %assert_end36
  %.not88 = icmp eq ptr %add.a1_strides, null, !dbg !15
  br i1 %.not88, label %if_end40, label %if_then39, !dbg !15, !prof !18

if_then39:                                        ; preds = %assert_end38
  %82 = load i64, ptr %add.a1_strides, align 8, !dbg !15
  %83 = icmp eq i64 %82, 259, !dbg !15
  %84 = getelementptr inbounds i64, ptr %add.a1_strides, i64 1, !dbg !15
  %85 = load i64, ptr %84, align 8, !dbg !15
  %86 = icmp eq i64 %85, 1, !dbg !15
  %87 = and i1 %83, %86, !dbg !15
  br i1 %87, label %if_end40, label %assert_fail41, !dbg !15, !prof !17

if_end40:                                         ; preds = %if_then39, %assert_end38
  %88 = load ptr, ptr %a1.handle, align 8, !dbg !15
  %.not89 = icmp eq ptr %88, null, !dbg !15
  br i1 %.not89, label %assert_fail43, label %assert_end44, !dbg !15, !prof !18

assert_fail41:                                    ; preds = %if_then39
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.16, ptr nonnull @.str.24, ptr nonnull @.str.9, ptr nonnull @.str.5, ptr nonnull @.str.25, ptr null), !dbg !15
  br label %common.ret

assert_fail43:                                    ; preds = %if_end40
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.16, ptr nonnull @.str.26, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.27), !dbg !15
  br label %common.ret

assert_end44:                                     ; preds = %if_end40
  %.not90 = icmp eq ptr %add.b1_strides, null, !dbg !15
  br i1 %.not90, label %if_end46, label %if_then45, !dbg !15, !prof !18

if_then45:                                        ; preds = %assert_end44
  %89 = load i64, ptr %add.b1_strides, align 8, !dbg !15
  %90 = icmp eq i64 %89, 1, !dbg !15
  br i1 %90, label %if_end46, label %assert_fail47, !dbg !15, !prof !17

if_end46:                                         ; preds = %if_then45, %assert_end44
  %91 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 1, i32 1, !dbg !15
  %92 = load i32, ptr %91, align 4, !dbg !15
  %93 = icmp eq i32 %dev_id, %92, !dbg !15
  br i1 %93, label %assert_end50, label %assert_fail49, !dbg !15, !prof !17

assert_fail47:                                    ; preds = %if_then45
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.22, ptr nonnull @.str.24, ptr nonnull @.str.12, ptr nonnull @.str.5, ptr nonnull @.str.25, ptr null), !dbg !15
  br label %common.ret

assert_fail49:                                    ; preds = %if_end46
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.28, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.5, ptr nonnull @.str.30, ptr nonnull @.str.31), !dbg !15
  br label %common.ret

assert_end50:                                     ; preds = %if_end46
  %94 = load ptr, ptr %b1.handle, align 8, !dbg !15
  %.not91 = icmp eq ptr %94, null, !dbg !15
  br i1 %.not91, label %assert_fail51, label %assert_end52, !dbg !15, !prof !18

assert_fail51:                                    ; preds = %assert_end50
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.22, ptr nonnull @.str.26, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.27), !dbg !15
  br label %common.ret

assert_end52:                                     ; preds = %assert_end50
  %.not92 = icmp eq ptr %add.T_add_strides, null, !dbg !15
  br i1 %.not92, label %if_end54, label %if_then53, !dbg !15, !prof !18

if_then53:                                        ; preds = %assert_end52
  %95 = load i64, ptr %add.T_add_strides, align 8, !dbg !15
  %96 = icmp eq i64 %95, 259, !dbg !15
  %97 = getelementptr inbounds i64, ptr %add.T_add_strides, i64 1, !dbg !15
  %98 = load i64, ptr %97, align 8, !dbg !15
  %99 = icmp eq i64 %98, 1, !dbg !15
  %100 = and i1 %96, %99, !dbg !15
  br i1 %100, label %if_end54, label %assert_fail55, !dbg !15, !prof !17

if_end54:                                         ; preds = %if_then53, %assert_end52
  %101 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 1, i32 1, !dbg !15
  %102 = load i32, ptr %101, align 4, !dbg !15
  %103 = icmp eq i32 %dev_id, %102, !dbg !15
  br i1 %103, label %assert_end58, label %assert_fail57, !dbg !15, !prof !17

assert_fail55:                                    ; preds = %if_then53
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.24, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.25, ptr null), !dbg !15
  br label %common.ret

assert_fail57:                                    ; preds = %if_end54
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.32, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.30, ptr nonnull @.str.31), !dbg !15
  br label %common.ret

assert_end58:                                     ; preds = %if_end54
  %104 = load ptr, ptr %T_add.handle, align 8, !dbg !15
  %.not93 = icmp eq ptr %104, null, !dbg !15
  br i1 %.not93, label %assert_fail59, label %assert_end60, !dbg !15, !prof !18

assert_fail59:                                    ; preds = %assert_end58
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.23, ptr nonnull @.str.26, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.5, ptr nonnull @.str.27), !dbg !15
  br label %common.ret

assert_end60:                                     ; preds = %assert_end58
  %105 = load i64, ptr %add.a1_shape, align 8, !dbg !15
  %106 = icmp eq i64 %105, 37, !dbg !15
  br i1 %106, label %assert_end62, label %assert_fail61, !dbg !15, !prof !17

assert_fail61:                                    ; preds = %assert_end60
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.34, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !15
  br label %common.ret

assert_end62:                                     ; preds = %assert_end60
  %107 = getelementptr inbounds i64, ptr %add.a1_shape, i64 1, !dbg !15
  %108 = load i64, ptr %107, align 8, !dbg !15
  %109 = icmp eq i64 %108, 259, !dbg !15
  br i1 %109, label %assert_end64, label %assert_fail63, !dbg !15, !prof !17

assert_fail63:                                    ; preds = %assert_end62
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.36, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.37), !dbg !15
  br label %common.ret

assert_end64:                                     ; preds = %assert_end62
  %110 = getelementptr inbounds %1, ptr %a1.handle, i64 0, i32 6, !dbg !15
  %111 = load i64, ptr %110, align 8, !dbg !15
  %112 = icmp eq i64 %111, 0, !dbg !15
  br i1 %112, label %assert_end66, label %assert_fail65, !dbg !15, !prof !17

assert_fail65:                                    ; preds = %assert_end64
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.38, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !15
  br label %common.ret

assert_end66:                                     ; preds = %assert_end64
  %113 = load i64, ptr %add.b1_shape, align 8, !dbg !15
  %114 = icmp eq i64 %113, 259, !dbg !15
  br i1 %114, label %assert_end68, label %assert_fail67, !dbg !15, !prof !17

assert_fail67:                                    ; preds = %assert_end66
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.39, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.37), !dbg !15
  br label %common.ret

assert_end68:                                     ; preds = %assert_end66
  %115 = getelementptr inbounds %1, ptr %b1.handle, i64 0, i32 6, !dbg !15
  %116 = load i64, ptr %115, align 8, !dbg !15
  %117 = icmp eq i64 %116, 0, !dbg !15
  br i1 %117, label %assert_end70, label %assert_fail69, !dbg !15, !prof !17

assert_fail69:                                    ; preds = %assert_end68
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.40, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !15
  br label %common.ret

assert_end70:                                     ; preds = %assert_end68
  %118 = load i64, ptr %add.T_add_shape, align 8, !dbg !15
  %119 = icmp eq i64 %118, 37, !dbg !15
  br i1 %119, label %assert_end72, label %assert_fail71, !dbg !15, !prof !17

assert_fail71:                                    ; preds = %assert_end70
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.41, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !15
  br label %common.ret

assert_end72:                                     ; preds = %assert_end70
  %120 = getelementptr inbounds i64, ptr %add.T_add_shape, i64 1, !dbg !15
  %121 = load i64, ptr %120, align 8, !dbg !15
  %122 = icmp eq i64 %121, 259, !dbg !15
  br i1 %122, label %assert_end74, label %assert_fail73, !dbg !15, !prof !17

assert_fail73:                                    ; preds = %assert_end72
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.42, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.37), !dbg !15
  br label %common.ret

assert_end74:                                     ; preds = %assert_end72
  %123 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 6, !dbg !15
  %124 = load i64, ptr %123, align 8, !dbg !15
  %125 = icmp eq i64 %124, 0, !dbg !15
  br i1 %125, label %assert_end76, label %assert_fail75, !dbg !15, !prof !17

assert_fail75:                                    ; preds = %assert_end74
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.43, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.5, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !15
  br label %common.ret

assert_end76:                                     ; preds = %assert_end74
  call void @llvm.dbg.declare(metadata ptr %88, metadata !34, metadata !DIExpression()), !dbg !15
  call void @llvm.assume(i1 true) [ "align"(ptr %88, i64 64) ], !dbg !15
  call void @llvm.dbg.declare(metadata ptr %94, metadata !37, metadata !DIExpression()), !dbg !15
  call void @llvm.assume(i1 true) [ "align"(ptr %94, i64 64) ], !dbg !15
  call void @llvm.dbg.declare(metadata ptr %104, metadata !38, metadata !DIExpression()), !dbg !15
  call void @llvm.assume(i1 true) [ "align"(ptr %104, i64 64) ], !dbg !15
  store i32 1, ptr %stack_ffi_any84, align 8, !dbg !15
  %126 = getelementptr inbounds %0, ptr %stack_ffi_any84, i64 0, i32 1, !dbg !15
  store i32 0, ptr %126, align 4, !dbg !15
  %127 = getelementptr inbounds %0, ptr %stack_ffi_any84, i64 0, i32 2, !dbg !15
  store i64 2, ptr %127, align 8, !dbg !15
  %128 = getelementptr inbounds %0, ptr %stack_ffi_any84, i64 1, i32 0, !dbg !15
  store i32 1, ptr %128, align 8, !dbg !15
  %129 = getelementptr inbounds %0, ptr %stack_ffi_any84, i64 1, i32 1, !dbg !15
  store i32 0, ptr %129, align 4, !dbg !15
  %130 = sext i32 %dev_id to i64, !dbg !15
  %131 = getelementptr inbounds %0, ptr %stack_ffi_any84, i64 1, i32 2, !dbg !15
  store i64 %130, ptr %131, align 8, !dbg !15
  %132 = getelementptr inbounds %0, ptr %stack_ffi_any84, i64 2, i32 0, !dbg !15
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(16) %132, i8 0, i64 16, i1 false), !dbg !15
  %133 = load ptr, ptr @__TVMFFIFunctionCall, align 8, !dbg !15, !tbaa !39
  %134 = load ptr, ptr @__TVMFFIHandleInitOnce, align 8, !dbg !15, !tbaa !39
  %135 = tail call i32 %134(ptr nonnull @.tvm_func.__tvm_set_device, ptr nonnull @__tvm_func_handle_init.__tvm_set_device), !dbg !15
  %136 = icmp eq i32 %135, 0, !dbg !15
  br i1 %136, label %call_end, label %common.ret, !dbg !15, !prof !17

call_end:                                         ; preds = %assert_end76
  %137 = load ptr, ptr @.tvm_func.__tvm_set_device, align 8, !dbg !15
  %138 = call i32 %133(ptr %137, ptr nonnull %stack_ffi_any84, i32 2, ptr nonnull %132), !dbg !15
  %139 = icmp eq i32 %138, 0, !dbg !15
  br i1 %139, label %call_end78, label %common.ret, !dbg !15, !prof !17

call_end78:                                       ; preds = %call_end
  %140 = call fastcc i32 @add_compute_(ptr nonnull %88, ptr nonnull %94, ptr nonnull %104, ptr nonnull %stack_ffi_any84), !dbg !15
  br label %common.ret
}

define dllexport i32 @__tvm_ffi_add1(ptr noalias nocapture readnone %self_handle, ptr noalias readonly %args, i32 %num_args, ptr noalias nocapture readnone %result) local_unnamed_addr #0 !dbg !42 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %self_handle, metadata !44, metadata !DIExpression()), !dbg !48
  tail call void @llvm.dbg.value(metadata ptr %args, metadata !45, metadata !DIExpression()), !dbg !48
  tail call void @llvm.dbg.value(metadata i32 %num_args, metadata !46, metadata !DIExpression()), !dbg !48
  tail call void @llvm.dbg.value(metadata ptr %result, metadata !47, metadata !DIExpression()), !dbg !48
  %stack_ffi_any84 = alloca [6 x %0], align 8, !dbg !48
  call void @llvm.dbg.declare(metadata ptr %stack_ffi_any84, metadata !49, metadata !DIExpression()), !dbg !48
  call void @llvm.dbg.declare(metadata ptr %stack_ffi_any84, metadata !49, metadata !DIExpression()), !dbg !48
  %0 = icmp eq i32 %num_args, 3, !dbg !48
  br i1 %0, label %assert_end, label %assert_fail, !dbg !48, !prof !17

common.ret:                                       ; preds = %call_end78, %call_end, %assert_end76, %assert_fail75, %assert_fail73, %assert_fail71, %assert_fail69, %assert_fail67, %assert_fail65, %assert_fail63, %assert_fail61, %assert_fail59, %assert_fail57, %assert_fail55, %assert_fail51, %assert_fail49, %assert_fail47, %assert_fail43, %assert_fail41, %assert_fail37, %assert_fail35, %assert_fail33, %assert_fail31, %assert_fail29, %assert_fail27, %assert_fail25, %assert_fail23, %assert_fail21, %assert_fail19, %assert_fail17, %assert_fail15, %assert_fail10, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail10 ], [ -1, %assert_fail15 ], [ -1, %assert_fail17 ], [ -1, %assert_fail19 ], [ -1, %assert_fail21 ], [ -1, %assert_fail23 ], [ -1, %assert_fail25 ], [ -1, %assert_fail27 ], [ -1, %assert_fail29 ], [ -1, %assert_fail31 ], [ -1, %assert_fail33 ], [ -1, %assert_fail35 ], [ -1, %assert_fail37 ], [ -1, %assert_fail41 ], [ -1, %assert_fail43 ], [ -1, %assert_fail47 ], [ -1, %assert_fail49 ], [ -1, %assert_fail51 ], [ -1, %assert_fail55 ], [ -1, %assert_fail57 ], [ -1, %assert_fail59 ], [ -1, %assert_fail61 ], [ -1, %assert_fail63 ], [ -1, %assert_fail65 ], [ -1, %assert_fail67 ], [ -1, %assert_fail69 ], [ -1, %assert_fail71 ], [ -1, %assert_fail73 ], [ -1, %assert_fail75 ], [ %135, %assert_end76 ], [ %138, %call_end ], [ %140, %call_end78 ]
  ret i32 %common.ret.op, !dbg !48

assert_fail:                                      ; preds = %entry
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.1, ptr nonnull @.str.2, ptr nonnull @.str.3, ptr nonnull @.str.4, ptr nonnull @.str.46, ptr nonnull @.str.6), !dbg !48
  br label %common.ret

assert_end:                                       ; preds = %entry
  %.not = icmp eq ptr %args, null, !dbg !48
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !48, !prof !18

assert_fail1:                                     ; preds = %assert_end
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 4, ptr nonnull @.str.7, ptr nonnull @.str.4, ptr nonnull @.str.46, ptr nonnull @.str.6, ptr null, ptr null), !dbg !48
  br label %common.ret

assert_end2:                                      ; preds = %assert_end
  %a2.type_index = load i32, ptr %args, align 4, !dbg !48
  call void @llvm.dbg.value(metadata i32 %a2.type_index, metadata !50, metadata !DIExpression()), !dbg !48
  call void @llvm.dbg.value(metadata i32 %a2.type_index, metadata !50, metadata !DIExpression()), !dbg !48
  %a2.type_index.fr = freeze i32 %a2.type_index, !dbg !48
  %1 = icmp sgt i32 %a2.type_index.fr, 63, !dbg !48
  br i1 %1, label %assert_end4, label %switch.early.test, !dbg !48

switch.early.test:                                ; preds = %assert_end2
  switch i32 %a2.type_index.fr, label %assert_fail3 [
    i32 0, label %if_else
    i32 4, label %if_else
    i32 7, label %if_else
  ], !dbg !48

assert_fail3:                                     ; preds = %switch.early.test
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !48
  br label %common.ret

assert_end4:                                      ; preds = %assert_end2
  %2 = icmp eq i32 %a2.type_index.fr, 70, !dbg !48
  br i1 %2, label %if_then, label %if_else, !dbg !48

if_then:                                          ; preds = %assert_end4
  %3 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !48
  %4 = load ptr, ptr %3, align 8, !dbg !48
  %5 = getelementptr inbounds i8, ptr %4, i64 24, !dbg !48
  br label %if_end, !dbg !48

if_else:                                          ; preds = %switch.early.test, %switch.early.test, %switch.early.test, %assert_end4
  %6 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !48
  %7 = load ptr, ptr %6, align 8, !dbg !48
  br label %if_end, !dbg !48

if_end:                                           ; preds = %if_else, %if_then
  %a2.handle = phi ptr [ %5, %if_then ], [ %7, %if_else ], !dbg !48
  call void @llvm.dbg.declare(metadata ptr %a2.handle, metadata !51, metadata !DIExpression()), !dbg !48
  call void @llvm.dbg.declare(metadata ptr %a2.handle, metadata !51, metadata !DIExpression()), !dbg !48
  %8 = getelementptr inbounds %0, ptr %args, i64 1, i32 0, !dbg !48
  %b2.type_index = load i32, ptr %8, align 4, !dbg !48
  call void @llvm.dbg.value(metadata i32 %b2.type_index, metadata !52, metadata !DIExpression()), !dbg !48
  call void @llvm.dbg.value(metadata i32 %b2.type_index, metadata !52, metadata !DIExpression()), !dbg !48
  %b2.type_index.fr = freeze i32 %b2.type_index, !dbg !48
  %9 = icmp sgt i32 %b2.type_index.fr, 63, !dbg !48
  br i1 %9, label %assert_end6, label %switch.early.test81, !dbg !48

switch.early.test81:                              ; preds = %if_end
  switch i32 %b2.type_index.fr, label %assert_fail5 [
    i32 0, label %if_else8
    i32 4, label %if_else8
    i32 7, label %if_else8
  ], !dbg !48

assert_fail5:                                     ; preds = %switch.early.test81
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !48
  br label %common.ret

assert_end6:                                      ; preds = %if_end
  %10 = icmp eq i32 %b2.type_index.fr, 70, !dbg !48
  br i1 %10, label %if_then7, label %if_else8, !dbg !48

if_then7:                                         ; preds = %assert_end6
  %11 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !48
  %12 = load ptr, ptr %11, align 8, !dbg !48
  %13 = getelementptr inbounds i8, ptr %12, i64 24, !dbg !48
  br label %if_end9, !dbg !48

if_else8:                                         ; preds = %switch.early.test81, %switch.early.test81, %switch.early.test81, %assert_end6
  %14 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !48
  %15 = load ptr, ptr %14, align 8, !dbg !48
  br label %if_end9, !dbg !48

if_end9:                                          ; preds = %if_else8, %if_then7
  %b2.handle = phi ptr [ %13, %if_then7 ], [ %15, %if_else8 ], !dbg !48
  call void @llvm.dbg.declare(metadata ptr %b2.handle, metadata !53, metadata !DIExpression()), !dbg !48
  call void @llvm.dbg.declare(metadata ptr %b2.handle, metadata !53, metadata !DIExpression()), !dbg !48
  %16 = getelementptr inbounds %0, ptr %args, i64 2, i32 0, !dbg !48
  %T_add.type_index = load i32, ptr %16, align 4, !dbg !48
  call void @llvm.dbg.value(metadata i32 %T_add.type_index, metadata !54, metadata !DIExpression()), !dbg !48
  call void @llvm.dbg.value(metadata i32 %T_add.type_index, metadata !54, metadata !DIExpression()), !dbg !48
  %T_add.type_index.fr = freeze i32 %T_add.type_index, !dbg !48
  %17 = icmp sgt i32 %T_add.type_index.fr, 63, !dbg !48
  br i1 %17, label %assert_end11, label %switch.early.test82, !dbg !48

switch.early.test82:                              ; preds = %if_end9
  switch i32 %T_add.type_index.fr, label %assert_fail10 [
    i32 0, label %if_else13
    i32 4, label %if_else13
    i32 7, label %if_else13
  ], !dbg !48

assert_fail10:                                    ; preds = %switch.early.test82
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !48
  br label %common.ret

assert_end11:                                     ; preds = %if_end9
  %18 = icmp eq i32 %T_add.type_index.fr, 70, !dbg !48
  br i1 %18, label %if_then12, label %if_else13, !dbg !48

if_then12:                                        ; preds = %assert_end11
  %19 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !48
  %20 = load ptr, ptr %19, align 8, !dbg !48
  %21 = getelementptr inbounds i8, ptr %20, i64 24, !dbg !48
  br label %if_end14, !dbg !48

if_else13:                                        ; preds = %switch.early.test82, %switch.early.test82, %switch.early.test82, %assert_end11
  %22 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !48
  %23 = load ptr, ptr %22, align 8, !dbg !48
  br label %if_end14, !dbg !48

if_end14:                                         ; preds = %if_else13, %if_then12
  %T_add.handle = phi ptr [ %21, %if_then12 ], [ %23, %if_else13 ], !dbg !48
  call void @llvm.dbg.declare(metadata ptr %T_add.handle, metadata !55, metadata !DIExpression()), !dbg !48
  call void @llvm.dbg.declare(metadata ptr %T_add.handle, metadata !55, metadata !DIExpression()), !dbg !48
  %.not85 = icmp eq ptr %a2.handle, null, !dbg !48
  br i1 %.not85, label %assert_fail15, label %assert_end16, !dbg !48, !prof !18

assert_fail15:                                    ; preds = %if_end14
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !48
  br label %common.ret

assert_end16:                                     ; preds = %if_end14
  %24 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 2, !dbg !48
  %25 = load i32, ptr %24, align 4, !dbg !48
  %26 = icmp eq i32 %25, 2, !dbg !48
  br i1 %26, label %assert_end18, label %assert_fail17, !dbg !48, !prof !17

assert_fail17:                                    ; preds = %assert_end16
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.47, ptr nonnull @.str.17, ptr nonnull @.str.9, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !48
  br label %common.ret

assert_end18:                                     ; preds = %assert_end16
  %27 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 3, i32 2, !dbg !48
  %28 = load i16, ptr %27, align 2, !dbg !48
  %29 = icmp eq i16 %28, 1, !dbg !48
  %30 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 3, i32 1, !dbg !48
  %31 = load i8, ptr %30, align 1, !dbg !48
  %32 = icmp eq i8 %31, 32, !dbg !48
  %33 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 3, i32 0, !dbg !48
  %34 = load i8, ptr %33, align 1, !dbg !48
  %35 = icmp eq i8 %34, 2, !dbg !48
  %36 = and i1 %32, %35, !dbg !48
  %37 = and i1 %29, %36, !dbg !48
  br i1 %37, label %assert_end20, label %assert_fail19, !dbg !48, !prof !17

assert_fail19:                                    ; preds = %assert_end18
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.47, ptr nonnull @.str.18, ptr nonnull @.str.9, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !48
  br label %common.ret

assert_end20:                                     ; preds = %assert_end18
  %38 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 4, !dbg !48
  %add1.a2_shape = load ptr, ptr %38, align 8, !dbg !48
  call void @llvm.dbg.declare(metadata ptr %add1.a2_shape, metadata !56, metadata !DIExpression()), !dbg !48
  call void @llvm.dbg.declare(metadata ptr %add1.a2_shape, metadata !56, metadata !DIExpression()), !dbg !48
  %39 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 5, !dbg !48
  %add1.a2_strides = load ptr, ptr %39, align 8, !dbg !48
  call void @llvm.dbg.declare(metadata ptr %add1.a2_strides, metadata !57, metadata !DIExpression()), !dbg !48
  call void @llvm.dbg.declare(metadata ptr %add1.a2_strides, metadata !57, metadata !DIExpression()), !dbg !48
  %40 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 1, i32 0, !dbg !48
  %41 = load i32, ptr %40, align 4, !dbg !48
  %42 = icmp eq i32 %41, 2, !dbg !48
  br i1 %42, label %assert_end22, label %assert_fail21, !dbg !48, !prof !17

assert_fail21:                                    ; preds = %assert_end20
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.47, ptr nonnull @.str.20, ptr nonnull @.str.9, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !48
  br label %common.ret

assert_end22:                                     ; preds = %assert_end20
  %43 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 1, i32 1, !dbg !48
  %dev_id = load i32, ptr %43, align 4, !dbg !48
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !58, metadata !DIExpression()), !dbg !48
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !58, metadata !DIExpression()), !dbg !48
  %.not86 = icmp eq ptr %b2.handle, null, !dbg !48
  br i1 %.not86, label %assert_fail23, label %assert_end24, !dbg !48, !prof !18

assert_fail23:                                    ; preds = %assert_end22
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !48
  br label %common.ret

assert_end24:                                     ; preds = %assert_end22
  %44 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 2, !dbg !48
  %45 = load i32, ptr %44, align 4, !dbg !48
  %46 = icmp eq i32 %45, 1, !dbg !48
  br i1 %46, label %assert_end26, label %assert_fail25, !dbg !48, !prof !17

assert_fail25:                                    ; preds = %assert_end24
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.48, ptr nonnull @.str.17, ptr nonnull @.str.12, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.12), !dbg !48
  br label %common.ret

assert_end26:                                     ; preds = %assert_end24
  %47 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 3, i32 2, !dbg !48
  %48 = load i16, ptr %47, align 2, !dbg !48
  %49 = icmp eq i16 %48, 1, !dbg !48
  %50 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 3, i32 1, !dbg !48
  %51 = load i8, ptr %50, align 1, !dbg !48
  %52 = icmp eq i8 %51, 32, !dbg !48
  %53 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 3, i32 0, !dbg !48
  %54 = load i8, ptr %53, align 1, !dbg !48
  %55 = icmp eq i8 %54, 2, !dbg !48
  %56 = and i1 %52, %55, !dbg !48
  %57 = and i1 %49, %56, !dbg !48
  br i1 %57, label %assert_end28, label %assert_fail27, !dbg !48, !prof !17

assert_fail27:                                    ; preds = %assert_end26
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.48, ptr nonnull @.str.18, ptr nonnull @.str.12, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !48
  br label %common.ret

assert_end28:                                     ; preds = %assert_end26
  %58 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 4, !dbg !48
  %add1.b2_shape = load ptr, ptr %58, align 8, !dbg !48
  call void @llvm.dbg.declare(metadata ptr %add1.b2_shape, metadata !59, metadata !DIExpression()), !dbg !48
  call void @llvm.dbg.declare(metadata ptr %add1.b2_shape, metadata !59, metadata !DIExpression()), !dbg !48
  %59 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 5, !dbg !48
  %add1.b2_strides = load ptr, ptr %59, align 8, !dbg !48
  call void @llvm.dbg.declare(metadata ptr %add1.b2_strides, metadata !60, metadata !DIExpression()), !dbg !48
  call void @llvm.dbg.declare(metadata ptr %add1.b2_strides, metadata !60, metadata !DIExpression()), !dbg !48
  %60 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 1, i32 0, !dbg !48
  %61 = load i32, ptr %60, align 4, !dbg !48
  %62 = icmp eq i32 %61, 2, !dbg !48
  br i1 %62, label %assert_end30, label %assert_fail29, !dbg !48, !prof !17

assert_fail29:                                    ; preds = %assert_end28
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.48, ptr nonnull @.str.20, ptr nonnull @.str.12, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !48
  br label %common.ret

assert_end30:                                     ; preds = %assert_end28
  %.not87 = icmp eq ptr %T_add.handle, null, !dbg !48
  br i1 %.not87, label %assert_fail31, label %assert_end32, !dbg !48, !prof !18

assert_fail31:                                    ; preds = %assert_end30
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !48
  br label %common.ret

assert_end32:                                     ; preds = %assert_end30
  %63 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 2, !dbg !48
  %64 = load i32, ptr %63, align 4, !dbg !48
  %65 = icmp eq i32 %64, 2, !dbg !48
  br i1 %65, label %assert_end34, label %assert_fail33, !dbg !48, !prof !17

assert_fail33:                                    ; preds = %assert_end32
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.17, ptr nonnull @.str.13, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !48
  br label %common.ret

assert_end34:                                     ; preds = %assert_end32
  %66 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 3, i32 2, !dbg !48
  %67 = load i16, ptr %66, align 2, !dbg !48
  %68 = icmp eq i16 %67, 1, !dbg !48
  %69 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 3, i32 1, !dbg !48
  %70 = load i8, ptr %69, align 1, !dbg !48
  %71 = icmp eq i8 %70, 32, !dbg !48
  %72 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 3, i32 0, !dbg !48
  %73 = load i8, ptr %72, align 1, !dbg !48
  %74 = icmp eq i8 %73, 2, !dbg !48
  %75 = and i1 %71, %74, !dbg !48
  %76 = and i1 %68, %75, !dbg !48
  br i1 %76, label %assert_end36, label %assert_fail35, !dbg !48, !prof !17

assert_fail35:                                    ; preds = %assert_end34
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.18, ptr nonnull @.str.13, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !48
  br label %common.ret

assert_end36:                                     ; preds = %assert_end34
  %77 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 4, !dbg !48
  %add1.T_add_shape = load ptr, ptr %77, align 8, !dbg !48
  call void @llvm.dbg.declare(metadata ptr %add1.T_add_shape, metadata !61, metadata !DIExpression()), !dbg !48
  call void @llvm.dbg.declare(metadata ptr %add1.T_add_shape, metadata !61, metadata !DIExpression()), !dbg !48
  %78 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 5, !dbg !48
  %add1.T_add_strides = load ptr, ptr %78, align 8, !dbg !48
  call void @llvm.dbg.declare(metadata ptr %add1.T_add_strides, metadata !62, metadata !DIExpression()), !dbg !48
  call void @llvm.dbg.declare(metadata ptr %add1.T_add_strides, metadata !62, metadata !DIExpression()), !dbg !48
  %79 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 1, i32 0, !dbg !48
  %80 = load i32, ptr %79, align 4, !dbg !48
  %81 = icmp eq i32 %80, 2, !dbg !48
  br i1 %81, label %assert_end38, label %assert_fail37, !dbg !48, !prof !17

assert_fail37:                                    ; preds = %assert_end36
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.20, ptr nonnull @.str.13, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !48
  br label %common.ret

assert_end38:                                     ; preds = %assert_end36
  %.not88 = icmp eq ptr %add1.a2_strides, null, !dbg !48
  br i1 %.not88, label %if_end40, label %if_then39, !dbg !48, !prof !18

if_then39:                                        ; preds = %assert_end38
  %82 = load i64, ptr %add1.a2_strides, align 8, !dbg !48
  %83 = icmp eq i64 %82, 67, !dbg !48
  %84 = getelementptr inbounds i64, ptr %add1.a2_strides, i64 1, !dbg !48
  %85 = load i64, ptr %84, align 8, !dbg !48
  %86 = icmp eq i64 %85, 1, !dbg !48
  %87 = and i1 %83, %86, !dbg !48
  br i1 %87, label %if_end40, label %assert_fail41, !dbg !48, !prof !17

if_end40:                                         ; preds = %if_then39, %assert_end38
  %88 = load ptr, ptr %a2.handle, align 8, !dbg !48
  %.not89 = icmp eq ptr %88, null, !dbg !48
  br i1 %.not89, label %assert_fail43, label %assert_end44, !dbg !48, !prof !18

assert_fail41:                                    ; preds = %if_then39
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.47, ptr nonnull @.str.24, ptr nonnull @.str.9, ptr nonnull @.str.46, ptr nonnull @.str.25, ptr null), !dbg !48
  br label %common.ret

assert_fail43:                                    ; preds = %if_end40
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.47, ptr nonnull @.str.26, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.46, ptr nonnull @.str.27), !dbg !48
  br label %common.ret

assert_end44:                                     ; preds = %if_end40
  %.not90 = icmp eq ptr %add1.b2_strides, null, !dbg !48
  br i1 %.not90, label %if_end46, label %if_then45, !dbg !48, !prof !18

if_then45:                                        ; preds = %assert_end44
  %89 = load i64, ptr %add1.b2_strides, align 8, !dbg !48
  %90 = icmp eq i64 %89, 1, !dbg !48
  br i1 %90, label %if_end46, label %assert_fail47, !dbg !48, !prof !17

if_end46:                                         ; preds = %if_then45, %assert_end44
  %91 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 1, i32 1, !dbg !48
  %92 = load i32, ptr %91, align 4, !dbg !48
  %93 = icmp eq i32 %dev_id, %92, !dbg !48
  br i1 %93, label %assert_end50, label %assert_fail49, !dbg !48, !prof !17

assert_fail47:                                    ; preds = %if_then45
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.48, ptr nonnull @.str.24, ptr nonnull @.str.12, ptr nonnull @.str.46, ptr nonnull @.str.25, ptr null), !dbg !48
  br label %common.ret

assert_fail49:                                    ; preds = %if_end46
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.49, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.46, ptr nonnull @.str.30, ptr nonnull @.str.50), !dbg !48
  br label %common.ret

assert_end50:                                     ; preds = %if_end46
  %94 = load ptr, ptr %b2.handle, align 8, !dbg !48
  %.not91 = icmp eq ptr %94, null, !dbg !48
  br i1 %.not91, label %assert_fail51, label %assert_end52, !dbg !48, !prof !18

assert_fail51:                                    ; preds = %assert_end50
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.48, ptr nonnull @.str.26, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.46, ptr nonnull @.str.27), !dbg !48
  br label %common.ret

assert_end52:                                     ; preds = %assert_end50
  %.not92 = icmp eq ptr %add1.T_add_strides, null, !dbg !48
  br i1 %.not92, label %if_end54, label %if_then53, !dbg !48, !prof !18

if_then53:                                        ; preds = %assert_end52
  %95 = load i64, ptr %add1.T_add_strides, align 8, !dbg !48
  %96 = icmp eq i64 %95, 67, !dbg !48
  %97 = getelementptr inbounds i64, ptr %add1.T_add_strides, i64 1, !dbg !48
  %98 = load i64, ptr %97, align 8, !dbg !48
  %99 = icmp eq i64 %98, 1, !dbg !48
  %100 = and i1 %96, %99, !dbg !48
  br i1 %100, label %if_end54, label %assert_fail55, !dbg !48, !prof !17

if_end54:                                         ; preds = %if_then53, %assert_end52
  %101 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 1, i32 1, !dbg !48
  %102 = load i32, ptr %101, align 4, !dbg !48
  %103 = icmp eq i32 %dev_id, %102, !dbg !48
  br i1 %103, label %assert_end58, label %assert_fail57, !dbg !48, !prof !17

assert_fail55:                                    ; preds = %if_then53
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.23, ptr nonnull @.str.24, ptr nonnull @.str.13, ptr nonnull @.str.46, ptr nonnull @.str.25, ptr null), !dbg !48
  br label %common.ret

assert_fail57:                                    ; preds = %if_end54
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.32, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.46, ptr nonnull @.str.30, ptr nonnull @.str.50), !dbg !48
  br label %common.ret

assert_end58:                                     ; preds = %if_end54
  %104 = load ptr, ptr %T_add.handle, align 8, !dbg !48
  %.not93 = icmp eq ptr %104, null, !dbg !48
  br i1 %.not93, label %assert_fail59, label %assert_end60, !dbg !48, !prof !18

assert_fail59:                                    ; preds = %assert_end58
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.23, ptr nonnull @.str.26, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.46, ptr nonnull @.str.27), !dbg !48
  br label %common.ret

assert_end60:                                     ; preds = %assert_end58
  %105 = load i64, ptr %add1.a2_shape, align 8, !dbg !48
  %106 = icmp eq i64 %105, 37, !dbg !48
  br i1 %106, label %assert_end62, label %assert_fail61, !dbg !48, !prof !17

assert_fail61:                                    ; preds = %assert_end60
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.51, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !48
  br label %common.ret

assert_end62:                                     ; preds = %assert_end60
  %107 = getelementptr inbounds i64, ptr %add1.a2_shape, i64 1, !dbg !48
  %108 = load i64, ptr %107, align 8, !dbg !48
  %109 = icmp eq i64 %108, 67, !dbg !48
  br i1 %109, label %assert_end64, label %assert_fail63, !dbg !48, !prof !17

assert_fail63:                                    ; preds = %assert_end62
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.52, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.53), !dbg !48
  br label %common.ret

assert_end64:                                     ; preds = %assert_end62
  %110 = getelementptr inbounds %1, ptr %a2.handle, i64 0, i32 6, !dbg !48
  %111 = load i64, ptr %110, align 8, !dbg !48
  %112 = icmp eq i64 %111, 0, !dbg !48
  br i1 %112, label %assert_end66, label %assert_fail65, !dbg !48, !prof !17

assert_fail65:                                    ; preds = %assert_end64
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.54, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !48
  br label %common.ret

assert_end66:                                     ; preds = %assert_end64
  %113 = load i64, ptr %add1.b2_shape, align 8, !dbg !48
  %114 = icmp eq i64 %113, 67, !dbg !48
  br i1 %114, label %assert_end68, label %assert_fail67, !dbg !48, !prof !17

assert_fail67:                                    ; preds = %assert_end66
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.55, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.53), !dbg !48
  br label %common.ret

assert_end68:                                     ; preds = %assert_end66
  %115 = getelementptr inbounds %1, ptr %b2.handle, i64 0, i32 6, !dbg !48
  %116 = load i64, ptr %115, align 8, !dbg !48
  %117 = icmp eq i64 %116, 0, !dbg !48
  br i1 %117, label %assert_end70, label %assert_fail69, !dbg !48, !prof !17

assert_fail69:                                    ; preds = %assert_end68
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.56, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !48
  br label %common.ret

assert_end70:                                     ; preds = %assert_end68
  %118 = load i64, ptr %add1.T_add_shape, align 8, !dbg !48
  %119 = icmp eq i64 %118, 37, !dbg !48
  br i1 %119, label %assert_end72, label %assert_fail71, !dbg !48, !prof !17

assert_fail71:                                    ; preds = %assert_end70
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.41, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !48
  br label %common.ret

assert_end72:                                     ; preds = %assert_end70
  %120 = getelementptr inbounds i64, ptr %add1.T_add_shape, i64 1, !dbg !48
  %121 = load i64, ptr %120, align 8, !dbg !48
  %122 = icmp eq i64 %121, 67, !dbg !48
  br i1 %122, label %assert_end74, label %assert_fail73, !dbg !48, !prof !17

assert_fail73:                                    ; preds = %assert_end72
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.42, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.53), !dbg !48
  br label %common.ret

assert_end74:                                     ; preds = %assert_end72
  %123 = getelementptr inbounds %1, ptr %T_add.handle, i64 0, i32 6, !dbg !48
  %124 = load i64, ptr %123, align 8, !dbg !48
  %125 = icmp eq i64 %124, 0, !dbg !48
  br i1 %125, label %assert_end76, label %assert_fail75, !dbg !48, !prof !17

assert_fail75:                                    ; preds = %assert_end74
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.43, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.46, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !48
  br label %common.ret

assert_end76:                                     ; preds = %assert_end74
  call void @llvm.dbg.declare(metadata ptr %88, metadata !63, metadata !DIExpression()), !dbg !48
  call void @llvm.assume(i1 true) [ "align"(ptr %88, i64 64) ], !dbg !48
  call void @llvm.dbg.declare(metadata ptr %94, metadata !64, metadata !DIExpression()), !dbg !48
  call void @llvm.assume(i1 true) [ "align"(ptr %94, i64 64) ], !dbg !48
  call void @llvm.dbg.declare(metadata ptr %104, metadata !65, metadata !DIExpression()), !dbg !48
  call void @llvm.assume(i1 true) [ "align"(ptr %104, i64 64) ], !dbg !48
  store i32 1, ptr %stack_ffi_any84, align 8, !dbg !48
  %126 = getelementptr inbounds %0, ptr %stack_ffi_any84, i64 0, i32 1, !dbg !48
  store i32 0, ptr %126, align 4, !dbg !48
  %127 = getelementptr inbounds %0, ptr %stack_ffi_any84, i64 0, i32 2, !dbg !48
  store i64 2, ptr %127, align 8, !dbg !48
  %128 = getelementptr inbounds %0, ptr %stack_ffi_any84, i64 1, i32 0, !dbg !48
  store i32 1, ptr %128, align 8, !dbg !48
  %129 = getelementptr inbounds %0, ptr %stack_ffi_any84, i64 1, i32 1, !dbg !48
  store i32 0, ptr %129, align 4, !dbg !48
  %130 = sext i32 %dev_id to i64, !dbg !48
  %131 = getelementptr inbounds %0, ptr %stack_ffi_any84, i64 1, i32 2, !dbg !48
  store i64 %130, ptr %131, align 8, !dbg !48
  %132 = getelementptr inbounds %0, ptr %stack_ffi_any84, i64 2, i32 0, !dbg !48
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(16) %132, i8 0, i64 16, i1 false), !dbg !48
  %133 = load ptr, ptr @__TVMFFIFunctionCall, align 8, !dbg !48, !tbaa !39
  %134 = load ptr, ptr @__TVMFFIHandleInitOnce, align 8, !dbg !48, !tbaa !39
  %135 = tail call i32 %134(ptr nonnull @.tvm_func.__tvm_set_device, ptr nonnull @__tvm_func_handle_init.__tvm_set_device), !dbg !48
  %136 = icmp eq i32 %135, 0, !dbg !48
  br i1 %136, label %call_end, label %common.ret, !dbg !48, !prof !17

call_end:                                         ; preds = %assert_end76
  %137 = load ptr, ptr @.tvm_func.__tvm_set_device, align 8, !dbg !48
  %138 = call i32 %133(ptr %137, ptr nonnull %stack_ffi_any84, i32 2, ptr nonnull %132), !dbg !48
  %139 = icmp eq i32 %138, 0, !dbg !48
  br i1 %139, label %call_end78, label %common.ret, !dbg !48, !prof !17

call_end78:                                       ; preds = %call_end
  %140 = call fastcc i32 @add1_compute_(ptr nonnull %88, ptr nonnull %94, ptr nonnull %104, ptr nonnull %stack_ffi_any84), !dbg !48
  br label %common.ret
}

define dllexport i32 @__tvm_ffi_matmul(ptr noalias nocapture readnone %self_handle, ptr noalias readonly %args, i32 %num_args, ptr noalias nocapture readnone %result) local_unnamed_addr #0 !dbg !66 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %self_handle, metadata !68, metadata !DIExpression()), !dbg !72
  tail call void @llvm.dbg.value(metadata ptr %args, metadata !69, metadata !DIExpression()), !dbg !72
  tail call void @llvm.dbg.value(metadata i32 %num_args, metadata !70, metadata !DIExpression()), !dbg !72
  tail call void @llvm.dbg.value(metadata ptr %result, metadata !71, metadata !DIExpression()), !dbg !72
  %stack_ffi_any86 = alloca [6 x %0], align 8, !dbg !72
  call void @llvm.dbg.declare(metadata ptr %stack_ffi_any86, metadata !73, metadata !DIExpression()), !dbg !72
  call void @llvm.dbg.declare(metadata ptr %stack_ffi_any86, metadata !73, metadata !DIExpression()), !dbg !72
  %0 = icmp eq i32 %num_args, 3, !dbg !72
  br i1 %0, label %assert_end, label %assert_fail, !dbg !72, !prof !17

common.ret:                                       ; preds = %call_end80, %call_end, %assert_end78, %assert_fail77, %assert_fail75, %assert_fail73, %assert_fail71, %assert_fail69, %assert_fail67, %assert_fail65, %assert_fail63, %assert_fail61, %assert_fail59, %assert_fail57, %assert_fail55, %assert_fail51, %assert_fail49, %assert_fail47, %assert_fail43, %assert_fail41, %assert_fail37, %assert_fail35, %assert_fail33, %assert_fail31, %assert_fail29, %assert_fail27, %assert_fail25, %assert_fail23, %assert_fail21, %assert_fail19, %assert_fail17, %assert_fail15, %assert_fail10, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail10 ], [ -1, %assert_fail15 ], [ -1, %assert_fail17 ], [ -1, %assert_fail19 ], [ -1, %assert_fail21 ], [ -1, %assert_fail23 ], [ -1, %assert_fail25 ], [ -1, %assert_fail27 ], [ -1, %assert_fail29 ], [ -1, %assert_fail31 ], [ -1, %assert_fail33 ], [ -1, %assert_fail35 ], [ -1, %assert_fail37 ], [ -1, %assert_fail41 ], [ -1, %assert_fail43 ], [ -1, %assert_fail47 ], [ -1, %assert_fail49 ], [ -1, %assert_fail51 ], [ -1, %assert_fail55 ], [ -1, %assert_fail57 ], [ -1, %assert_fail59 ], [ -1, %assert_fail61 ], [ -1, %assert_fail63 ], [ -1, %assert_fail65 ], [ -1, %assert_fail67 ], [ -1, %assert_fail69 ], [ -1, %assert_fail71 ], [ -1, %assert_fail73 ], [ -1, %assert_fail75 ], [ -1, %assert_fail77 ], [ %142, %assert_end78 ], [ %145, %call_end ], [ %147, %call_end80 ]
  ret i32 %common.ret.op, !dbg !72

assert_fail:                                      ; preds = %entry
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.1, ptr nonnull @.str.2, ptr nonnull @.str.3, ptr nonnull @.str.4, ptr nonnull @.str.58, ptr nonnull @.str.6), !dbg !72
  br label %common.ret

assert_end:                                       ; preds = %entry
  %.not = icmp eq ptr %args, null, !dbg !72
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !72, !prof !18

assert_fail1:                                     ; preds = %assert_end
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 4, ptr nonnull @.str.7, ptr nonnull @.str.4, ptr nonnull @.str.58, ptr nonnull @.str.6, ptr null, ptr null), !dbg !72
  br label %common.ret

assert_end2:                                      ; preds = %assert_end
  %x.type_index = load i32, ptr %args, align 4, !dbg !72
  call void @llvm.dbg.value(metadata i32 %x.type_index, metadata !74, metadata !DIExpression()), !dbg !72
  call void @llvm.dbg.value(metadata i32 %x.type_index, metadata !74, metadata !DIExpression()), !dbg !72
  %x.type_index.fr = freeze i32 %x.type_index, !dbg !72
  %1 = icmp sgt i32 %x.type_index.fr, 63, !dbg !72
  br i1 %1, label %assert_end4, label %switch.early.test, !dbg !72

switch.early.test:                                ; preds = %assert_end2
  switch i32 %x.type_index.fr, label %assert_fail3 [
    i32 0, label %if_else
    i32 4, label %if_else
    i32 7, label %if_else
  ], !dbg !72

assert_fail3:                                     ; preds = %switch.early.test
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !72
  br label %common.ret

assert_end4:                                      ; preds = %assert_end2
  %2 = icmp eq i32 %x.type_index.fr, 70, !dbg !72
  br i1 %2, label %if_then, label %if_else, !dbg !72

if_then:                                          ; preds = %assert_end4
  %3 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !72
  %4 = load ptr, ptr %3, align 8, !dbg !72
  %5 = getelementptr inbounds i8, ptr %4, i64 24, !dbg !72
  br label %if_end, !dbg !72

if_else:                                          ; preds = %switch.early.test, %switch.early.test, %switch.early.test, %assert_end4
  %6 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !72
  %7 = load ptr, ptr %6, align 8, !dbg !72
  br label %if_end, !dbg !72

if_end:                                           ; preds = %if_else, %if_then
  %x.handle = phi ptr [ %5, %if_then ], [ %7, %if_else ], !dbg !72
  call void @llvm.dbg.declare(metadata ptr %x.handle, metadata !75, metadata !DIExpression()), !dbg !72
  call void @llvm.dbg.declare(metadata ptr %x.handle, metadata !75, metadata !DIExpression()), !dbg !72
  %8 = getelementptr inbounds %0, ptr %args, i64 1, i32 0, !dbg !72
  %w1.type_index = load i32, ptr %8, align 4, !dbg !72
  call void @llvm.dbg.value(metadata i32 %w1.type_index, metadata !76, metadata !DIExpression()), !dbg !72
  call void @llvm.dbg.value(metadata i32 %w1.type_index, metadata !76, metadata !DIExpression()), !dbg !72
  %w1.type_index.fr = freeze i32 %w1.type_index, !dbg !72
  %9 = icmp sgt i32 %w1.type_index.fr, 63, !dbg !72
  br i1 %9, label %assert_end6, label %switch.early.test83, !dbg !72

switch.early.test83:                              ; preds = %if_end
  switch i32 %w1.type_index.fr, label %assert_fail5 [
    i32 0, label %if_else8
    i32 4, label %if_else8
    i32 7, label %if_else8
  ], !dbg !72

assert_fail5:                                     ; preds = %switch.early.test83
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !72
  br label %common.ret

assert_end6:                                      ; preds = %if_end
  %10 = icmp eq i32 %w1.type_index.fr, 70, !dbg !72
  br i1 %10, label %if_then7, label %if_else8, !dbg !72

if_then7:                                         ; preds = %assert_end6
  %11 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !72
  %12 = load ptr, ptr %11, align 8, !dbg !72
  %13 = getelementptr inbounds i8, ptr %12, i64 24, !dbg !72
  br label %if_end9, !dbg !72

if_else8:                                         ; preds = %switch.early.test83, %switch.early.test83, %switch.early.test83, %assert_end6
  %14 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !72
  %15 = load ptr, ptr %14, align 8, !dbg !72
  br label %if_end9, !dbg !72

if_end9:                                          ; preds = %if_else8, %if_then7
  %w1.handle = phi ptr [ %13, %if_then7 ], [ %15, %if_else8 ], !dbg !72
  call void @llvm.dbg.declare(metadata ptr %w1.handle, metadata !77, metadata !DIExpression()), !dbg !72
  call void @llvm.dbg.declare(metadata ptr %w1.handle, metadata !77, metadata !DIExpression()), !dbg !72
  %16 = getelementptr inbounds %0, ptr %args, i64 2, i32 0, !dbg !72
  %matmul.type_index = load i32, ptr %16, align 4, !dbg !72
  call void @llvm.dbg.value(metadata i32 %matmul.type_index, metadata !78, metadata !DIExpression()), !dbg !72
  call void @llvm.dbg.value(metadata i32 %matmul.type_index, metadata !78, metadata !DIExpression()), !dbg !72
  %matmul.type_index.fr = freeze i32 %matmul.type_index, !dbg !72
  %17 = icmp sgt i32 %matmul.type_index.fr, 63, !dbg !72
  br i1 %17, label %assert_end11, label %switch.early.test84, !dbg !72

switch.early.test84:                              ; preds = %if_end9
  switch i32 %matmul.type_index.fr, label %assert_fail10 [
    i32 0, label %if_else13
    i32 4, label %if_else13
    i32 7, label %if_else13
  ], !dbg !72

assert_fail10:                                    ; preds = %switch.early.test84
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !72
  br label %common.ret

assert_end11:                                     ; preds = %if_end9
  %18 = icmp eq i32 %matmul.type_index.fr, 70, !dbg !72
  br i1 %18, label %if_then12, label %if_else13, !dbg !72

if_then12:                                        ; preds = %assert_end11
  %19 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !72
  %20 = load ptr, ptr %19, align 8, !dbg !72
  %21 = getelementptr inbounds i8, ptr %20, i64 24, !dbg !72
  br label %if_end14, !dbg !72

if_else13:                                        ; preds = %switch.early.test84, %switch.early.test84, %switch.early.test84, %assert_end11
  %22 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !72
  %23 = load ptr, ptr %22, align 8, !dbg !72
  br label %if_end14, !dbg !72

if_end14:                                         ; preds = %if_else13, %if_then12
  %matmul.handle = phi ptr [ %21, %if_then12 ], [ %23, %if_else13 ], !dbg !72
  call void @llvm.dbg.declare(metadata ptr %matmul.handle, metadata !79, metadata !DIExpression()), !dbg !72
  call void @llvm.dbg.declare(metadata ptr %matmul.handle, metadata !79, metadata !DIExpression()), !dbg !72
  %.not87 = icmp eq ptr %x.handle, null, !dbg !72
  br i1 %.not87, label %assert_fail15, label %assert_end16, !dbg !72, !prof !18

assert_fail15:                                    ; preds = %if_end14
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !72
  br label %common.ret

assert_end16:                                     ; preds = %if_end14
  %24 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 2, !dbg !72
  %25 = load i32, ptr %24, align 4, !dbg !72
  %26 = icmp eq i32 %25, 2, !dbg !72
  br i1 %26, label %assert_end18, label %assert_fail17, !dbg !72, !prof !17

assert_fail17:                                    ; preds = %assert_end16
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.59, ptr nonnull @.str.17, ptr nonnull @.str.9, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !72
  br label %common.ret

assert_end18:                                     ; preds = %assert_end16
  %27 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 3, i32 2, !dbg !72
  %28 = load i16, ptr %27, align 2, !dbg !72
  %29 = icmp eq i16 %28, 1, !dbg !72
  %30 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 3, i32 1, !dbg !72
  %31 = load i8, ptr %30, align 1, !dbg !72
  %32 = icmp eq i8 %31, 32, !dbg !72
  %33 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 3, i32 0, !dbg !72
  %34 = load i8, ptr %33, align 1, !dbg !72
  %35 = icmp eq i8 %34, 2, !dbg !72
  %36 = and i1 %32, %35, !dbg !72
  %37 = and i1 %29, %36, !dbg !72
  br i1 %37, label %assert_end20, label %assert_fail19, !dbg !72, !prof !17

assert_fail19:                                    ; preds = %assert_end18
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.59, ptr nonnull @.str.18, ptr nonnull @.str.9, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !72
  br label %common.ret

assert_end20:                                     ; preds = %assert_end18
  %38 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 4, !dbg !72
  %matmul.x_shape = load ptr, ptr %38, align 8, !dbg !72
  call void @llvm.dbg.declare(metadata ptr %matmul.x_shape, metadata !80, metadata !DIExpression()), !dbg !72
  call void @llvm.dbg.declare(metadata ptr %matmul.x_shape, metadata !80, metadata !DIExpression()), !dbg !72
  %39 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 5, !dbg !72
  %matmul.x_strides = load ptr, ptr %39, align 8, !dbg !72
  call void @llvm.dbg.declare(metadata ptr %matmul.x_strides, metadata !81, metadata !DIExpression()), !dbg !72
  call void @llvm.dbg.declare(metadata ptr %matmul.x_strides, metadata !81, metadata !DIExpression()), !dbg !72
  %40 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 1, i32 0, !dbg !72
  %41 = load i32, ptr %40, align 4, !dbg !72
  %42 = icmp eq i32 %41, 2, !dbg !72
  br i1 %42, label %assert_end22, label %assert_fail21, !dbg !72, !prof !17

assert_fail21:                                    ; preds = %assert_end20
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.59, ptr nonnull @.str.20, ptr nonnull @.str.9, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !72
  br label %common.ret

assert_end22:                                     ; preds = %assert_end20
  %43 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 1, i32 1, !dbg !72
  %dev_id = load i32, ptr %43, align 4, !dbg !72
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !82, metadata !DIExpression()), !dbg !72
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !82, metadata !DIExpression()), !dbg !72
  %.not88 = icmp eq ptr %w1.handle, null, !dbg !72
  br i1 %.not88, label %assert_fail23, label %assert_end24, !dbg !72, !prof !18

assert_fail23:                                    ; preds = %assert_end22
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !72
  br label %common.ret

assert_end24:                                     ; preds = %assert_end22
  %44 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 2, !dbg !72
  %45 = load i32, ptr %44, align 4, !dbg !72
  %46 = icmp eq i32 %45, 2, !dbg !72
  br i1 %46, label %assert_end26, label %assert_fail25, !dbg !72, !prof !17

assert_fail25:                                    ; preds = %assert_end24
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.60, ptr nonnull @.str.17, ptr nonnull @.str.12, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !72
  br label %common.ret

assert_end26:                                     ; preds = %assert_end24
  %47 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 3, i32 2, !dbg !72
  %48 = load i16, ptr %47, align 2, !dbg !72
  %49 = icmp eq i16 %48, 1, !dbg !72
  %50 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 3, i32 1, !dbg !72
  %51 = load i8, ptr %50, align 1, !dbg !72
  %52 = icmp eq i8 %51, 32, !dbg !72
  %53 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 3, i32 0, !dbg !72
  %54 = load i8, ptr %53, align 1, !dbg !72
  %55 = icmp eq i8 %54, 2, !dbg !72
  %56 = and i1 %52, %55, !dbg !72
  %57 = and i1 %49, %56, !dbg !72
  br i1 %57, label %assert_end28, label %assert_fail27, !dbg !72, !prof !17

assert_fail27:                                    ; preds = %assert_end26
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.60, ptr nonnull @.str.18, ptr nonnull @.str.12, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !72
  br label %common.ret

assert_end28:                                     ; preds = %assert_end26
  %58 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 4, !dbg !72
  %matmul.w1_shape = load ptr, ptr %58, align 8, !dbg !72
  call void @llvm.dbg.declare(metadata ptr %matmul.w1_shape, metadata !83, metadata !DIExpression()), !dbg !72
  call void @llvm.dbg.declare(metadata ptr %matmul.w1_shape, metadata !83, metadata !DIExpression()), !dbg !72
  %59 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 5, !dbg !72
  %matmul.w1_strides = load ptr, ptr %59, align 8, !dbg !72
  call void @llvm.dbg.declare(metadata ptr %matmul.w1_strides, metadata !84, metadata !DIExpression()), !dbg !72
  call void @llvm.dbg.declare(metadata ptr %matmul.w1_strides, metadata !84, metadata !DIExpression()), !dbg !72
  %60 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 1, i32 0, !dbg !72
  %61 = load i32, ptr %60, align 4, !dbg !72
  %62 = icmp eq i32 %61, 2, !dbg !72
  br i1 %62, label %assert_end30, label %assert_fail29, !dbg !72, !prof !17

assert_fail29:                                    ; preds = %assert_end28
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.60, ptr nonnull @.str.20, ptr nonnull @.str.12, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !72
  br label %common.ret

assert_end30:                                     ; preds = %assert_end28
  %.not89 = icmp eq ptr %matmul.handle, null, !dbg !72
  br i1 %.not89, label %assert_fail31, label %assert_end32, !dbg !72, !prof !18

assert_fail31:                                    ; preds = %assert_end30
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !72
  br label %common.ret

assert_end32:                                     ; preds = %assert_end30
  %63 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 2, !dbg !72
  %64 = load i32, ptr %63, align 4, !dbg !72
  %65 = icmp eq i32 %64, 2, !dbg !72
  br i1 %65, label %assert_end34, label %assert_fail33, !dbg !72, !prof !17

assert_fail33:                                    ; preds = %assert_end32
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.61, ptr nonnull @.str.17, ptr nonnull @.str.13, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !72
  br label %common.ret

assert_end34:                                     ; preds = %assert_end32
  %66 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 3, i32 2, !dbg !72
  %67 = load i16, ptr %66, align 2, !dbg !72
  %68 = icmp eq i16 %67, 1, !dbg !72
  %69 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 3, i32 1, !dbg !72
  %70 = load i8, ptr %69, align 1, !dbg !72
  %71 = icmp eq i8 %70, 32, !dbg !72
  %72 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 3, i32 0, !dbg !72
  %73 = load i8, ptr %72, align 1, !dbg !72
  %74 = icmp eq i8 %73, 2, !dbg !72
  %75 = and i1 %71, %74, !dbg !72
  %76 = and i1 %68, %75, !dbg !72
  br i1 %76, label %assert_end36, label %assert_fail35, !dbg !72, !prof !17

assert_fail35:                                    ; preds = %assert_end34
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.61, ptr nonnull @.str.18, ptr nonnull @.str.13, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !72
  br label %common.ret

assert_end36:                                     ; preds = %assert_end34
  %77 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 4, !dbg !72
  %matmul.matmul_shape = load ptr, ptr %77, align 8, !dbg !72
  call void @llvm.dbg.declare(metadata ptr %matmul.matmul_shape, metadata !85, metadata !DIExpression()), !dbg !72
  call void @llvm.dbg.declare(metadata ptr %matmul.matmul_shape, metadata !85, metadata !DIExpression()), !dbg !72
  %78 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 5, !dbg !72
  %matmul.matmul_strides = load ptr, ptr %78, align 8, !dbg !72
  call void @llvm.dbg.declare(metadata ptr %matmul.matmul_strides, metadata !86, metadata !DIExpression()), !dbg !72
  call void @llvm.dbg.declare(metadata ptr %matmul.matmul_strides, metadata !86, metadata !DIExpression()), !dbg !72
  %79 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 1, i32 0, !dbg !72
  %80 = load i32, ptr %79, align 4, !dbg !72
  %81 = icmp eq i32 %80, 2, !dbg !72
  br i1 %81, label %assert_end38, label %assert_fail37, !dbg !72, !prof !17

assert_fail37:                                    ; preds = %assert_end36
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.61, ptr nonnull @.str.20, ptr nonnull @.str.13, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !72
  br label %common.ret

assert_end38:                                     ; preds = %assert_end36
  %.not90 = icmp eq ptr %matmul.x_strides, null, !dbg !72
  br i1 %.not90, label %if_end40, label %if_then39, !dbg !72, !prof !18

if_then39:                                        ; preds = %assert_end38
  %82 = load i64, ptr %matmul.x_strides, align 8, !dbg !72
  %83 = icmp eq i64 %82, 131, !dbg !72
  %84 = getelementptr inbounds i64, ptr %matmul.x_strides, i64 1, !dbg !72
  %85 = load i64, ptr %84, align 8, !dbg !72
  %86 = icmp eq i64 %85, 1, !dbg !72
  %87 = and i1 %83, %86, !dbg !72
  br i1 %87, label %if_end40, label %assert_fail41, !dbg !72, !prof !17

if_end40:                                         ; preds = %if_then39, %assert_end38
  %88 = load ptr, ptr %x.handle, align 8, !dbg !72
  %.not91 = icmp eq ptr %88, null, !dbg !72
  br i1 %.not91, label %assert_fail43, label %assert_end44, !dbg !72, !prof !18

assert_fail41:                                    ; preds = %if_then39
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.59, ptr nonnull @.str.24, ptr nonnull @.str.9, ptr nonnull @.str.58, ptr nonnull @.str.25, ptr null), !dbg !72
  br label %common.ret

assert_fail43:                                    ; preds = %if_end40
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.59, ptr nonnull @.str.26, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.58, ptr nonnull @.str.27), !dbg !72
  br label %common.ret

assert_end44:                                     ; preds = %if_end40
  %.not92 = icmp eq ptr %matmul.w1_strides, null, !dbg !72
  br i1 %.not92, label %if_end46, label %if_then45, !dbg !72, !prof !18

if_then45:                                        ; preds = %assert_end44
  %89 = load i64, ptr %matmul.w1_strides, align 8, !dbg !72
  %90 = icmp eq i64 %89, 259, !dbg !72
  %91 = getelementptr inbounds i64, ptr %matmul.w1_strides, i64 1, !dbg !72
  %92 = load i64, ptr %91, align 8, !dbg !72
  %93 = icmp eq i64 %92, 1, !dbg !72
  %94 = and i1 %90, %93, !dbg !72
  br i1 %94, label %if_end46, label %assert_fail47, !dbg !72, !prof !17

if_end46:                                         ; preds = %if_then45, %assert_end44
  %95 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 1, i32 1, !dbg !72
  %96 = load i32, ptr %95, align 4, !dbg !72
  %97 = icmp eq i32 %dev_id, %96, !dbg !72
  br i1 %97, label %assert_end50, label %assert_fail49, !dbg !72, !prof !17

assert_fail47:                                    ; preds = %if_then45
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.60, ptr nonnull @.str.24, ptr nonnull @.str.12, ptr nonnull @.str.58, ptr nonnull @.str.25, ptr null), !dbg !72
  br label %common.ret

assert_fail49:                                    ; preds = %if_end46
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.62, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.58, ptr nonnull @.str.30, ptr nonnull @.str.63), !dbg !72
  br label %common.ret

assert_end50:                                     ; preds = %if_end46
  %98 = load ptr, ptr %w1.handle, align 8, !dbg !72
  %.not93 = icmp eq ptr %98, null, !dbg !72
  br i1 %.not93, label %assert_fail51, label %assert_end52, !dbg !72, !prof !18

assert_fail51:                                    ; preds = %assert_end50
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.60, ptr nonnull @.str.26, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.58, ptr nonnull @.str.27), !dbg !72
  br label %common.ret

assert_end52:                                     ; preds = %assert_end50
  %.not94 = icmp eq ptr %matmul.matmul_strides, null, !dbg !72
  br i1 %.not94, label %if_end54, label %if_then53, !dbg !72, !prof !18

if_then53:                                        ; preds = %assert_end52
  %99 = load i64, ptr %matmul.matmul_strides, align 8, !dbg !72
  %100 = icmp eq i64 %99, 259, !dbg !72
  %101 = getelementptr inbounds i64, ptr %matmul.matmul_strides, i64 1, !dbg !72
  %102 = load i64, ptr %101, align 8, !dbg !72
  %103 = icmp eq i64 %102, 1, !dbg !72
  %104 = and i1 %100, %103, !dbg !72
  br i1 %104, label %if_end54, label %assert_fail55, !dbg !72, !prof !17

if_end54:                                         ; preds = %if_then53, %assert_end52
  %105 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 1, i32 1, !dbg !72
  %106 = load i32, ptr %105, align 4, !dbg !72
  %107 = icmp eq i32 %dev_id, %106, !dbg !72
  br i1 %107, label %assert_end58, label %assert_fail57, !dbg !72, !prof !17

assert_fail55:                                    ; preds = %if_then53
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.61, ptr nonnull @.str.24, ptr nonnull @.str.13, ptr nonnull @.str.58, ptr nonnull @.str.25, ptr null), !dbg !72
  br label %common.ret

assert_fail57:                                    ; preds = %if_end54
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.64, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.58, ptr nonnull @.str.30, ptr nonnull @.str.63), !dbg !72
  br label %common.ret

assert_end58:                                     ; preds = %if_end54
  %108 = load ptr, ptr %matmul.handle, align 8, !dbg !72
  %.not95 = icmp eq ptr %108, null, !dbg !72
  br i1 %.not95, label %assert_fail59, label %assert_end60, !dbg !72, !prof !18

assert_fail59:                                    ; preds = %assert_end58
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.61, ptr nonnull @.str.26, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.58, ptr nonnull @.str.27), !dbg !72
  br label %common.ret

assert_end60:                                     ; preds = %assert_end58
  %109 = load i64, ptr %matmul.x_shape, align 8, !dbg !72
  %110 = icmp eq i64 %109, 37, !dbg !72
  br i1 %110, label %assert_end62, label %assert_fail61, !dbg !72, !prof !17

assert_fail61:                                    ; preds = %assert_end60
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.65, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !72
  br label %common.ret

assert_end62:                                     ; preds = %assert_end60
  %111 = getelementptr inbounds i64, ptr %matmul.x_shape, i64 1, !dbg !72
  %112 = load i64, ptr %111, align 8, !dbg !72
  %113 = icmp eq i64 %112, 131, !dbg !72
  br i1 %113, label %assert_end64, label %assert_fail63, !dbg !72, !prof !17

assert_fail63:                                    ; preds = %assert_end62
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.66, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.67), !dbg !72
  br label %common.ret

assert_end64:                                     ; preds = %assert_end62
  %114 = getelementptr inbounds %1, ptr %x.handle, i64 0, i32 6, !dbg !72
  %115 = load i64, ptr %114, align 8, !dbg !72
  %116 = icmp eq i64 %115, 0, !dbg !72
  br i1 %116, label %assert_end66, label %assert_fail65, !dbg !72, !prof !17

assert_fail65:                                    ; preds = %assert_end64
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.68, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !72
  br label %common.ret

assert_end66:                                     ; preds = %assert_end64
  %117 = load i64, ptr %matmul.w1_shape, align 8, !dbg !72
  %118 = icmp eq i64 %117, 131, !dbg !72
  br i1 %118, label %assert_end68, label %assert_fail67, !dbg !72, !prof !17

assert_fail67:                                    ; preds = %assert_end66
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.69, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.67), !dbg !72
  br label %common.ret

assert_end68:                                     ; preds = %assert_end66
  %119 = getelementptr inbounds i64, ptr %matmul.w1_shape, i64 1, !dbg !72
  %120 = load i64, ptr %119, align 8, !dbg !72
  %121 = icmp eq i64 %120, 259, !dbg !72
  br i1 %121, label %assert_end70, label %assert_fail69, !dbg !72, !prof !17

assert_fail69:                                    ; preds = %assert_end68
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.70, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.37), !dbg !72
  br label %common.ret

assert_end70:                                     ; preds = %assert_end68
  %122 = getelementptr inbounds %1, ptr %w1.handle, i64 0, i32 6, !dbg !72
  %123 = load i64, ptr %122, align 8, !dbg !72
  %124 = icmp eq i64 %123, 0, !dbg !72
  br i1 %124, label %assert_end72, label %assert_fail71, !dbg !72, !prof !17

assert_fail71:                                    ; preds = %assert_end70
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.71, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !72
  br label %common.ret

assert_end72:                                     ; preds = %assert_end70
  %125 = load i64, ptr %matmul.matmul_shape, align 8, !dbg !72
  %126 = icmp eq i64 %125, 37, !dbg !72
  br i1 %126, label %assert_end74, label %assert_fail73, !dbg !72, !prof !17

assert_fail73:                                    ; preds = %assert_end72
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.72, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !72
  br label %common.ret

assert_end74:                                     ; preds = %assert_end72
  %127 = getelementptr inbounds i64, ptr %matmul.matmul_shape, i64 1, !dbg !72
  %128 = load i64, ptr %127, align 8, !dbg !72
  %129 = icmp eq i64 %128, 259, !dbg !72
  br i1 %129, label %assert_end76, label %assert_fail75, !dbg !72, !prof !17

assert_fail75:                                    ; preds = %assert_end74
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.73, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.37), !dbg !72
  br label %common.ret

assert_end76:                                     ; preds = %assert_end74
  %130 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 6, !dbg !72
  %131 = load i64, ptr %130, align 8, !dbg !72
  %132 = icmp eq i64 %131, 0, !dbg !72
  br i1 %132, label %assert_end78, label %assert_fail77, !dbg !72, !prof !17

assert_fail77:                                    ; preds = %assert_end76
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.74, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.58, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !72
  br label %common.ret

assert_end78:                                     ; preds = %assert_end76
  call void @llvm.dbg.declare(metadata ptr %88, metadata !87, metadata !DIExpression()), !dbg !72
  call void @llvm.assume(i1 true) [ "align"(ptr %88, i64 64) ], !dbg !72
  call void @llvm.dbg.declare(metadata ptr %98, metadata !88, metadata !DIExpression()), !dbg !72
  call void @llvm.assume(i1 true) [ "align"(ptr %98, i64 64) ], !dbg !72
  call void @llvm.dbg.declare(metadata ptr %108, metadata !89, metadata !DIExpression()), !dbg !72
  call void @llvm.assume(i1 true) [ "align"(ptr %108, i64 64) ], !dbg !72
  store i32 1, ptr %stack_ffi_any86, align 8, !dbg !72
  %133 = getelementptr inbounds %0, ptr %stack_ffi_any86, i64 0, i32 1, !dbg !72
  store i32 0, ptr %133, align 4, !dbg !72
  %134 = getelementptr inbounds %0, ptr %stack_ffi_any86, i64 0, i32 2, !dbg !72
  store i64 2, ptr %134, align 8, !dbg !72
  %135 = getelementptr inbounds %0, ptr %stack_ffi_any86, i64 1, i32 0, !dbg !72
  store i32 1, ptr %135, align 8, !dbg !72
  %136 = getelementptr inbounds %0, ptr %stack_ffi_any86, i64 1, i32 1, !dbg !72
  store i32 0, ptr %136, align 4, !dbg !72
  %137 = sext i32 %dev_id to i64, !dbg !72
  %138 = getelementptr inbounds %0, ptr %stack_ffi_any86, i64 1, i32 2, !dbg !72
  store i64 %137, ptr %138, align 8, !dbg !72
  %139 = getelementptr inbounds %0, ptr %stack_ffi_any86, i64 2, i32 0, !dbg !72
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(16) %139, i8 0, i64 16, i1 false), !dbg !72
  %140 = load ptr, ptr @__TVMFFIFunctionCall, align 8, !dbg !72, !tbaa !39
  %141 = load ptr, ptr @__TVMFFIHandleInitOnce, align 8, !dbg !72, !tbaa !39
  %142 = tail call i32 %141(ptr nonnull @.tvm_func.__tvm_set_device, ptr nonnull @__tvm_func_handle_init.__tvm_set_device), !dbg !72
  %143 = icmp eq i32 %142, 0, !dbg !72
  br i1 %143, label %call_end, label %common.ret, !dbg !72, !prof !17

call_end:                                         ; preds = %assert_end78
  %144 = load ptr, ptr @.tvm_func.__tvm_set_device, align 8, !dbg !72
  %145 = call i32 %140(ptr %144, ptr nonnull %stack_ffi_any86, i32 2, ptr nonnull %139), !dbg !72
  %146 = icmp eq i32 %145, 0, !dbg !72
  br i1 %146, label %call_end80, label %common.ret, !dbg !72, !prof !17

call_end80:                                       ; preds = %call_end
  %147 = call fastcc i32 @matmul_compute_(ptr nonnull %88, ptr nonnull %98, ptr nonnull %108, ptr nonnull %stack_ffi_any86), !dbg !72
  br label %common.ret
}

define dllexport i32 @__tvm_ffi_matmul1(ptr noalias nocapture readnone %self_handle, ptr noalias readonly %args, i32 %num_args, ptr noalias nocapture readnone %result) local_unnamed_addr #0 !dbg !90 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %self_handle, metadata !92, metadata !DIExpression()), !dbg !96
  tail call void @llvm.dbg.value(metadata ptr %args, metadata !93, metadata !DIExpression()), !dbg !96
  tail call void @llvm.dbg.value(metadata i32 %num_args, metadata !94, metadata !DIExpression()), !dbg !96
  tail call void @llvm.dbg.value(metadata ptr %result, metadata !95, metadata !DIExpression()), !dbg !96
  %stack_ffi_any86 = alloca [6 x %0], align 8, !dbg !96
  call void @llvm.dbg.declare(metadata ptr %stack_ffi_any86, metadata !97, metadata !DIExpression()), !dbg !96
  call void @llvm.dbg.declare(metadata ptr %stack_ffi_any86, metadata !97, metadata !DIExpression()), !dbg !96
  %0 = icmp eq i32 %num_args, 3, !dbg !96
  br i1 %0, label %assert_end, label %assert_fail, !dbg !96, !prof !17

common.ret:                                       ; preds = %call_end80, %call_end, %assert_end78, %assert_fail77, %assert_fail75, %assert_fail73, %assert_fail71, %assert_fail69, %assert_fail67, %assert_fail65, %assert_fail63, %assert_fail61, %assert_fail59, %assert_fail57, %assert_fail55, %assert_fail51, %assert_fail49, %assert_fail47, %assert_fail43, %assert_fail41, %assert_fail37, %assert_fail35, %assert_fail33, %assert_fail31, %assert_fail29, %assert_fail27, %assert_fail25, %assert_fail23, %assert_fail21, %assert_fail19, %assert_fail17, %assert_fail15, %assert_fail10, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail10 ], [ -1, %assert_fail15 ], [ -1, %assert_fail17 ], [ -1, %assert_fail19 ], [ -1, %assert_fail21 ], [ -1, %assert_fail23 ], [ -1, %assert_fail25 ], [ -1, %assert_fail27 ], [ -1, %assert_fail29 ], [ -1, %assert_fail31 ], [ -1, %assert_fail33 ], [ -1, %assert_fail35 ], [ -1, %assert_fail37 ], [ -1, %assert_fail41 ], [ -1, %assert_fail43 ], [ -1, %assert_fail47 ], [ -1, %assert_fail49 ], [ -1, %assert_fail51 ], [ -1, %assert_fail55 ], [ -1, %assert_fail57 ], [ -1, %assert_fail59 ], [ -1, %assert_fail61 ], [ -1, %assert_fail63 ], [ -1, %assert_fail65 ], [ -1, %assert_fail67 ], [ -1, %assert_fail69 ], [ -1, %assert_fail71 ], [ -1, %assert_fail73 ], [ -1, %assert_fail75 ], [ -1, %assert_fail77 ], [ %142, %assert_end78 ], [ %145, %call_end ], [ %147, %call_end80 ]
  ret i32 %common.ret.op, !dbg !96

assert_fail:                                      ; preds = %entry
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.1, ptr nonnull @.str.2, ptr nonnull @.str.3, ptr nonnull @.str.4, ptr nonnull @.str.76, ptr nonnull @.str.6), !dbg !96
  br label %common.ret

assert_end:                                       ; preds = %entry
  %.not = icmp eq ptr %args, null, !dbg !96
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !96, !prof !18

assert_fail1:                                     ; preds = %assert_end
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 4, ptr nonnull @.str.7, ptr nonnull @.str.4, ptr nonnull @.str.76, ptr nonnull @.str.6, ptr null, ptr null), !dbg !96
  br label %common.ret

assert_end2:                                      ; preds = %assert_end
  %h.type_index = load i32, ptr %args, align 4, !dbg !96
  call void @llvm.dbg.value(metadata i32 %h.type_index, metadata !98, metadata !DIExpression()), !dbg !96
  call void @llvm.dbg.value(metadata i32 %h.type_index, metadata !98, metadata !DIExpression()), !dbg !96
  %h.type_index.fr = freeze i32 %h.type_index, !dbg !96
  %1 = icmp sgt i32 %h.type_index.fr, 63, !dbg !96
  br i1 %1, label %assert_end4, label %switch.early.test, !dbg !96

switch.early.test:                                ; preds = %assert_end2
  switch i32 %h.type_index.fr, label %assert_fail3 [
    i32 0, label %if_else
    i32 4, label %if_else
    i32 7, label %if_else
  ], !dbg !96

assert_fail3:                                     ; preds = %switch.early.test
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !96
  br label %common.ret

assert_end4:                                      ; preds = %assert_end2
  %2 = icmp eq i32 %h.type_index.fr, 70, !dbg !96
  br i1 %2, label %if_then, label %if_else, !dbg !96

if_then:                                          ; preds = %assert_end4
  %3 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !96
  %4 = load ptr, ptr %3, align 8, !dbg !96
  %5 = getelementptr inbounds i8, ptr %4, i64 24, !dbg !96
  br label %if_end, !dbg !96

if_else:                                          ; preds = %switch.early.test, %switch.early.test, %switch.early.test, %assert_end4
  %6 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !96
  %7 = load ptr, ptr %6, align 8, !dbg !96
  br label %if_end, !dbg !96

if_end:                                           ; preds = %if_else, %if_then
  %h.handle = phi ptr [ %5, %if_then ], [ %7, %if_else ], !dbg !96
  call void @llvm.dbg.declare(metadata ptr %h.handle, metadata !99, metadata !DIExpression()), !dbg !96
  call void @llvm.dbg.declare(metadata ptr %h.handle, metadata !99, metadata !DIExpression()), !dbg !96
  %8 = getelementptr inbounds %0, ptr %args, i64 1, i32 0, !dbg !96
  %w2.type_index = load i32, ptr %8, align 4, !dbg !96
  call void @llvm.dbg.value(metadata i32 %w2.type_index, metadata !100, metadata !DIExpression()), !dbg !96
  call void @llvm.dbg.value(metadata i32 %w2.type_index, metadata !100, metadata !DIExpression()), !dbg !96
  %w2.type_index.fr = freeze i32 %w2.type_index, !dbg !96
  %9 = icmp sgt i32 %w2.type_index.fr, 63, !dbg !96
  br i1 %9, label %assert_end6, label %switch.early.test83, !dbg !96

switch.early.test83:                              ; preds = %if_end
  switch i32 %w2.type_index.fr, label %assert_fail5 [
    i32 0, label %if_else8
    i32 4, label %if_else8
    i32 7, label %if_else8
  ], !dbg !96

assert_fail5:                                     ; preds = %switch.early.test83
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !96
  br label %common.ret

assert_end6:                                      ; preds = %if_end
  %10 = icmp eq i32 %w2.type_index.fr, 70, !dbg !96
  br i1 %10, label %if_then7, label %if_else8, !dbg !96

if_then7:                                         ; preds = %assert_end6
  %11 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !96
  %12 = load ptr, ptr %11, align 8, !dbg !96
  %13 = getelementptr inbounds i8, ptr %12, i64 24, !dbg !96
  br label %if_end9, !dbg !96

if_else8:                                         ; preds = %switch.early.test83, %switch.early.test83, %switch.early.test83, %assert_end6
  %14 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !96
  %15 = load ptr, ptr %14, align 8, !dbg !96
  br label %if_end9, !dbg !96

if_end9:                                          ; preds = %if_else8, %if_then7
  %w2.handle = phi ptr [ %13, %if_then7 ], [ %15, %if_else8 ], !dbg !96
  call void @llvm.dbg.declare(metadata ptr %w2.handle, metadata !101, metadata !DIExpression()), !dbg !96
  call void @llvm.dbg.declare(metadata ptr %w2.handle, metadata !101, metadata !DIExpression()), !dbg !96
  %16 = getelementptr inbounds %0, ptr %args, i64 2, i32 0, !dbg !96
  %matmul.type_index = load i32, ptr %16, align 4, !dbg !96
  call void @llvm.dbg.value(metadata i32 %matmul.type_index, metadata !102, metadata !DIExpression()), !dbg !96
  call void @llvm.dbg.value(metadata i32 %matmul.type_index, metadata !102, metadata !DIExpression()), !dbg !96
  %matmul.type_index.fr = freeze i32 %matmul.type_index, !dbg !96
  %17 = icmp sgt i32 %matmul.type_index.fr, 63, !dbg !96
  br i1 %17, label %assert_end11, label %switch.early.test84, !dbg !96

switch.early.test84:                              ; preds = %if_end9
  switch i32 %matmul.type_index.fr, label %assert_fail10 [
    i32 0, label %if_else13
    i32 4, label %if_else13
    i32 7, label %if_else13
  ], !dbg !96

assert_fail10:                                    ; preds = %switch.early.test84
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !96
  br label %common.ret

assert_end11:                                     ; preds = %if_end9
  %18 = icmp eq i32 %matmul.type_index.fr, 70, !dbg !96
  br i1 %18, label %if_then12, label %if_else13, !dbg !96

if_then12:                                        ; preds = %assert_end11
  %19 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !96
  %20 = load ptr, ptr %19, align 8, !dbg !96
  %21 = getelementptr inbounds i8, ptr %20, i64 24, !dbg !96
  br label %if_end14, !dbg !96

if_else13:                                        ; preds = %switch.early.test84, %switch.early.test84, %switch.early.test84, %assert_end11
  %22 = getelementptr inbounds %0, ptr %args, i64 2, i32 2, !dbg !96
  %23 = load ptr, ptr %22, align 8, !dbg !96
  br label %if_end14, !dbg !96

if_end14:                                         ; preds = %if_else13, %if_then12
  %matmul.handle = phi ptr [ %21, %if_then12 ], [ %23, %if_else13 ], !dbg !96
  call void @llvm.dbg.declare(metadata ptr %matmul.handle, metadata !103, metadata !DIExpression()), !dbg !96
  call void @llvm.dbg.declare(metadata ptr %matmul.handle, metadata !103, metadata !DIExpression()), !dbg !96
  %.not87 = icmp eq ptr %h.handle, null, !dbg !96
  br i1 %.not87, label %assert_fail15, label %assert_end16, !dbg !96, !prof !18

assert_fail15:                                    ; preds = %if_end14
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !96
  br label %common.ret

assert_end16:                                     ; preds = %if_end14
  %24 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 2, !dbg !96
  %25 = load i32, ptr %24, align 4, !dbg !96
  %26 = icmp eq i32 %25, 2, !dbg !96
  br i1 %26, label %assert_end18, label %assert_fail17, !dbg !96, !prof !17

assert_fail17:                                    ; preds = %assert_end16
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.77, ptr nonnull @.str.17, ptr nonnull @.str.9, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !96
  br label %common.ret

assert_end18:                                     ; preds = %assert_end16
  %27 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 3, i32 2, !dbg !96
  %28 = load i16, ptr %27, align 2, !dbg !96
  %29 = icmp eq i16 %28, 1, !dbg !96
  %30 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 3, i32 1, !dbg !96
  %31 = load i8, ptr %30, align 1, !dbg !96
  %32 = icmp eq i8 %31, 32, !dbg !96
  %33 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 3, i32 0, !dbg !96
  %34 = load i8, ptr %33, align 1, !dbg !96
  %35 = icmp eq i8 %34, 2, !dbg !96
  %36 = and i1 %32, %35, !dbg !96
  %37 = and i1 %29, %36, !dbg !96
  br i1 %37, label %assert_end20, label %assert_fail19, !dbg !96, !prof !17

assert_fail19:                                    ; preds = %assert_end18
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.77, ptr nonnull @.str.18, ptr nonnull @.str.9, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !96
  br label %common.ret

assert_end20:                                     ; preds = %assert_end18
  %38 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 4, !dbg !96
  %matmul1.h_shape = load ptr, ptr %38, align 8, !dbg !96
  call void @llvm.dbg.declare(metadata ptr %matmul1.h_shape, metadata !104, metadata !DIExpression()), !dbg !96
  call void @llvm.dbg.declare(metadata ptr %matmul1.h_shape, metadata !104, metadata !DIExpression()), !dbg !96
  %39 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 5, !dbg !96
  %matmul1.h_strides = load ptr, ptr %39, align 8, !dbg !96
  call void @llvm.dbg.declare(metadata ptr %matmul1.h_strides, metadata !105, metadata !DIExpression()), !dbg !96
  call void @llvm.dbg.declare(metadata ptr %matmul1.h_strides, metadata !105, metadata !DIExpression()), !dbg !96
  %40 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 1, i32 0, !dbg !96
  %41 = load i32, ptr %40, align 4, !dbg !96
  %42 = icmp eq i32 %41, 2, !dbg !96
  br i1 %42, label %assert_end22, label %assert_fail21, !dbg !96, !prof !17

assert_fail21:                                    ; preds = %assert_end20
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.77, ptr nonnull @.str.20, ptr nonnull @.str.9, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !96
  br label %common.ret

assert_end22:                                     ; preds = %assert_end20
  %43 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 1, i32 1, !dbg !96
  %dev_id = load i32, ptr %43, align 4, !dbg !96
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !106, metadata !DIExpression()), !dbg !96
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !106, metadata !DIExpression()), !dbg !96
  %.not88 = icmp eq ptr %w2.handle, null, !dbg !96
  br i1 %.not88, label %assert_fail23, label %assert_end24, !dbg !96, !prof !18

assert_fail23:                                    ; preds = %assert_end22
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !96
  br label %common.ret

assert_end24:                                     ; preds = %assert_end22
  %44 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 2, !dbg !96
  %45 = load i32, ptr %44, align 4, !dbg !96
  %46 = icmp eq i32 %45, 2, !dbg !96
  br i1 %46, label %assert_end26, label %assert_fail25, !dbg !96, !prof !17

assert_fail25:                                    ; preds = %assert_end24
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.78, ptr nonnull @.str.17, ptr nonnull @.str.12, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !96
  br label %common.ret

assert_end26:                                     ; preds = %assert_end24
  %47 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 3, i32 2, !dbg !96
  %48 = load i16, ptr %47, align 2, !dbg !96
  %49 = icmp eq i16 %48, 1, !dbg !96
  %50 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 3, i32 1, !dbg !96
  %51 = load i8, ptr %50, align 1, !dbg !96
  %52 = icmp eq i8 %51, 32, !dbg !96
  %53 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 3, i32 0, !dbg !96
  %54 = load i8, ptr %53, align 1, !dbg !96
  %55 = icmp eq i8 %54, 2, !dbg !96
  %56 = and i1 %52, %55, !dbg !96
  %57 = and i1 %49, %56, !dbg !96
  br i1 %57, label %assert_end28, label %assert_fail27, !dbg !96, !prof !17

assert_fail27:                                    ; preds = %assert_end26
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.78, ptr nonnull @.str.18, ptr nonnull @.str.12, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !96
  br label %common.ret

assert_end28:                                     ; preds = %assert_end26
  %58 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 4, !dbg !96
  %matmul1.w2_shape = load ptr, ptr %58, align 8, !dbg !96
  call void @llvm.dbg.declare(metadata ptr %matmul1.w2_shape, metadata !107, metadata !DIExpression()), !dbg !96
  call void @llvm.dbg.declare(metadata ptr %matmul1.w2_shape, metadata !107, metadata !DIExpression()), !dbg !96
  %59 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 5, !dbg !96
  %matmul1.w2_strides = load ptr, ptr %59, align 8, !dbg !96
  call void @llvm.dbg.declare(metadata ptr %matmul1.w2_strides, metadata !108, metadata !DIExpression()), !dbg !96
  call void @llvm.dbg.declare(metadata ptr %matmul1.w2_strides, metadata !108, metadata !DIExpression()), !dbg !96
  %60 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 1, i32 0, !dbg !96
  %61 = load i32, ptr %60, align 4, !dbg !96
  %62 = icmp eq i32 %61, 2, !dbg !96
  br i1 %62, label %assert_end30, label %assert_fail29, !dbg !96, !prof !17

assert_fail29:                                    ; preds = %assert_end28
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.78, ptr nonnull @.str.20, ptr nonnull @.str.12, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !96
  br label %common.ret

assert_end30:                                     ; preds = %assert_end28
  %.not89 = icmp eq ptr %matmul.handle, null, !dbg !96
  br i1 %.not89, label %assert_fail31, label %assert_end32, !dbg !96, !prof !18

assert_fail31:                                    ; preds = %assert_end30
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !96
  br label %common.ret

assert_end32:                                     ; preds = %assert_end30
  %63 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 2, !dbg !96
  %64 = load i32, ptr %63, align 4, !dbg !96
  %65 = icmp eq i32 %64, 2, !dbg !96
  br i1 %65, label %assert_end34, label %assert_fail33, !dbg !96, !prof !17

assert_fail33:                                    ; preds = %assert_end32
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.61, ptr nonnull @.str.17, ptr nonnull @.str.13, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !96
  br label %common.ret

assert_end34:                                     ; preds = %assert_end32
  %66 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 3, i32 2, !dbg !96
  %67 = load i16, ptr %66, align 2, !dbg !96
  %68 = icmp eq i16 %67, 1, !dbg !96
  %69 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 3, i32 1, !dbg !96
  %70 = load i8, ptr %69, align 1, !dbg !96
  %71 = icmp eq i8 %70, 32, !dbg !96
  %72 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 3, i32 0, !dbg !96
  %73 = load i8, ptr %72, align 1, !dbg !96
  %74 = icmp eq i8 %73, 2, !dbg !96
  %75 = and i1 %71, %74, !dbg !96
  %76 = and i1 %68, %75, !dbg !96
  br i1 %76, label %assert_end36, label %assert_fail35, !dbg !96, !prof !17

assert_fail35:                                    ; preds = %assert_end34
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.61, ptr nonnull @.str.18, ptr nonnull @.str.13, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !96
  br label %common.ret

assert_end36:                                     ; preds = %assert_end34
  %77 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 4, !dbg !96
  %matmul1.matmul_shape = load ptr, ptr %77, align 8, !dbg !96
  call void @llvm.dbg.declare(metadata ptr %matmul1.matmul_shape, metadata !109, metadata !DIExpression()), !dbg !96
  call void @llvm.dbg.declare(metadata ptr %matmul1.matmul_shape, metadata !109, metadata !DIExpression()), !dbg !96
  %78 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 5, !dbg !96
  %matmul1.matmul_strides = load ptr, ptr %78, align 8, !dbg !96
  call void @llvm.dbg.declare(metadata ptr %matmul1.matmul_strides, metadata !110, metadata !DIExpression()), !dbg !96
  call void @llvm.dbg.declare(metadata ptr %matmul1.matmul_strides, metadata !110, metadata !DIExpression()), !dbg !96
  %79 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 1, i32 0, !dbg !96
  %80 = load i32, ptr %79, align 4, !dbg !96
  %81 = icmp eq i32 %80, 2, !dbg !96
  br i1 %81, label %assert_end38, label %assert_fail37, !dbg !96, !prof !17

assert_fail37:                                    ; preds = %assert_end36
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.61, ptr nonnull @.str.20, ptr nonnull @.str.13, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !96
  br label %common.ret

assert_end38:                                     ; preds = %assert_end36
  %.not90 = icmp eq ptr %matmul1.h_strides, null, !dbg !96
  br i1 %.not90, label %if_end40, label %if_then39, !dbg !96, !prof !18

if_then39:                                        ; preds = %assert_end38
  %82 = load i64, ptr %matmul1.h_strides, align 8, !dbg !96
  %83 = icmp eq i64 %82, 259, !dbg !96
  %84 = getelementptr inbounds i64, ptr %matmul1.h_strides, i64 1, !dbg !96
  %85 = load i64, ptr %84, align 8, !dbg !96
  %86 = icmp eq i64 %85, 1, !dbg !96
  %87 = and i1 %83, %86, !dbg !96
  br i1 %87, label %if_end40, label %assert_fail41, !dbg !96, !prof !17

if_end40:                                         ; preds = %if_then39, %assert_end38
  %88 = load ptr, ptr %h.handle, align 8, !dbg !96
  %.not91 = icmp eq ptr %88, null, !dbg !96
  br i1 %.not91, label %assert_fail43, label %assert_end44, !dbg !96, !prof !18

assert_fail41:                                    ; preds = %if_then39
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.77, ptr nonnull @.str.24, ptr nonnull @.str.9, ptr nonnull @.str.76, ptr nonnull @.str.25, ptr null), !dbg !96
  br label %common.ret

assert_fail43:                                    ; preds = %if_end40
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.77, ptr nonnull @.str.26, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.76, ptr nonnull @.str.27), !dbg !96
  br label %common.ret

assert_end44:                                     ; preds = %if_end40
  %.not92 = icmp eq ptr %matmul1.w2_strides, null, !dbg !96
  br i1 %.not92, label %if_end46, label %if_then45, !dbg !96, !prof !18

if_then45:                                        ; preds = %assert_end44
  %89 = load i64, ptr %matmul1.w2_strides, align 8, !dbg !96
  %90 = icmp eq i64 %89, 67, !dbg !96
  %91 = getelementptr inbounds i64, ptr %matmul1.w2_strides, i64 1, !dbg !96
  %92 = load i64, ptr %91, align 8, !dbg !96
  %93 = icmp eq i64 %92, 1, !dbg !96
  %94 = and i1 %90, %93, !dbg !96
  br i1 %94, label %if_end46, label %assert_fail47, !dbg !96, !prof !17

if_end46:                                         ; preds = %if_then45, %assert_end44
  %95 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 1, i32 1, !dbg !96
  %96 = load i32, ptr %95, align 4, !dbg !96
  %97 = icmp eq i32 %dev_id, %96, !dbg !96
  br i1 %97, label %assert_end50, label %assert_fail49, !dbg !96, !prof !17

assert_fail47:                                    ; preds = %if_then45
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.78, ptr nonnull @.str.24, ptr nonnull @.str.12, ptr nonnull @.str.76, ptr nonnull @.str.25, ptr null), !dbg !96
  br label %common.ret

assert_fail49:                                    ; preds = %if_end46
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.79, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.76, ptr nonnull @.str.30, ptr nonnull @.str.80), !dbg !96
  br label %common.ret

assert_end50:                                     ; preds = %if_end46
  %98 = load ptr, ptr %w2.handle, align 8, !dbg !96
  %.not93 = icmp eq ptr %98, null, !dbg !96
  br i1 %.not93, label %assert_fail51, label %assert_end52, !dbg !96, !prof !18

assert_fail51:                                    ; preds = %assert_end50
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.78, ptr nonnull @.str.26, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.76, ptr nonnull @.str.27), !dbg !96
  br label %common.ret

assert_end52:                                     ; preds = %assert_end50
  %.not94 = icmp eq ptr %matmul1.matmul_strides, null, !dbg !96
  br i1 %.not94, label %if_end54, label %if_then53, !dbg !96, !prof !18

if_then53:                                        ; preds = %assert_end52
  %99 = load i64, ptr %matmul1.matmul_strides, align 8, !dbg !96
  %100 = icmp eq i64 %99, 67, !dbg !96
  %101 = getelementptr inbounds i64, ptr %matmul1.matmul_strides, i64 1, !dbg !96
  %102 = load i64, ptr %101, align 8, !dbg !96
  %103 = icmp eq i64 %102, 1, !dbg !96
  %104 = and i1 %100, %103, !dbg !96
  br i1 %104, label %if_end54, label %assert_fail55, !dbg !96, !prof !17

if_end54:                                         ; preds = %if_then53, %assert_end52
  %105 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 1, i32 1, !dbg !96
  %106 = load i32, ptr %105, align 4, !dbg !96
  %107 = icmp eq i32 %dev_id, %106, !dbg !96
  br i1 %107, label %assert_end58, label %assert_fail57, !dbg !96, !prof !17

assert_fail55:                                    ; preds = %if_then53
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.61, ptr nonnull @.str.24, ptr nonnull @.str.13, ptr nonnull @.str.76, ptr nonnull @.str.25, ptr null), !dbg !96
  br label %common.ret

assert_fail57:                                    ; preds = %if_end54
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.64, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.76, ptr nonnull @.str.30, ptr nonnull @.str.80), !dbg !96
  br label %common.ret

assert_end58:                                     ; preds = %if_end54
  %108 = load ptr, ptr %matmul.handle, align 8, !dbg !96
  %.not95 = icmp eq ptr %108, null, !dbg !96
  br i1 %.not95, label %assert_fail59, label %assert_end60, !dbg !96, !prof !18

assert_fail59:                                    ; preds = %assert_end58
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.61, ptr nonnull @.str.26, ptr nonnull @.str.13, ptr nonnull @.str.4, ptr nonnull @.str.76, ptr nonnull @.str.27), !dbg !96
  br label %common.ret

assert_end60:                                     ; preds = %assert_end58
  %109 = load i64, ptr %matmul1.h_shape, align 8, !dbg !96
  %110 = icmp eq i64 %109, 37, !dbg !96
  br i1 %110, label %assert_end62, label %assert_fail61, !dbg !96, !prof !17

assert_fail61:                                    ; preds = %assert_end60
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.81, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !96
  br label %common.ret

assert_end62:                                     ; preds = %assert_end60
  %111 = getelementptr inbounds i64, ptr %matmul1.h_shape, i64 1, !dbg !96
  %112 = load i64, ptr %111, align 8, !dbg !96
  %113 = icmp eq i64 %112, 259, !dbg !96
  br i1 %113, label %assert_end64, label %assert_fail63, !dbg !96, !prof !17

assert_fail63:                                    ; preds = %assert_end62
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.82, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.37), !dbg !96
  br label %common.ret

assert_end64:                                     ; preds = %assert_end62
  %114 = getelementptr inbounds %1, ptr %h.handle, i64 0, i32 6, !dbg !96
  %115 = load i64, ptr %114, align 8, !dbg !96
  %116 = icmp eq i64 %115, 0, !dbg !96
  br i1 %116, label %assert_end66, label %assert_fail65, !dbg !96, !prof !17

assert_fail65:                                    ; preds = %assert_end64
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.83, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !96
  br label %common.ret

assert_end66:                                     ; preds = %assert_end64
  %117 = load i64, ptr %matmul1.w2_shape, align 8, !dbg !96
  %118 = icmp eq i64 %117, 259, !dbg !96
  br i1 %118, label %assert_end68, label %assert_fail67, !dbg !96, !prof !17

assert_fail67:                                    ; preds = %assert_end66
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.84, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.37), !dbg !96
  br label %common.ret

assert_end68:                                     ; preds = %assert_end66
  %119 = getelementptr inbounds i64, ptr %matmul1.w2_shape, i64 1, !dbg !96
  %120 = load i64, ptr %119, align 8, !dbg !96
  %121 = icmp eq i64 %120, 67, !dbg !96
  br i1 %121, label %assert_end70, label %assert_fail69, !dbg !96, !prof !17

assert_fail69:                                    ; preds = %assert_end68
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.85, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.53), !dbg !96
  br label %common.ret

assert_end70:                                     ; preds = %assert_end68
  %122 = getelementptr inbounds %1, ptr %w2.handle, i64 0, i32 6, !dbg !96
  %123 = load i64, ptr %122, align 8, !dbg !96
  %124 = icmp eq i64 %123, 0, !dbg !96
  br i1 %124, label %assert_end72, label %assert_fail71, !dbg !96, !prof !17

assert_fail71:                                    ; preds = %assert_end70
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.86, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !96
  br label %common.ret

assert_end72:                                     ; preds = %assert_end70
  %125 = load i64, ptr %matmul1.matmul_shape, align 8, !dbg !96
  %126 = icmp eq i64 %125, 37, !dbg !96
  br i1 %126, label %assert_end74, label %assert_fail73, !dbg !96, !prof !17

assert_fail73:                                    ; preds = %assert_end72
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.72, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !96
  br label %common.ret

assert_end74:                                     ; preds = %assert_end72
  %127 = getelementptr inbounds i64, ptr %matmul1.matmul_shape, i64 1, !dbg !96
  %128 = load i64, ptr %127, align 8, !dbg !96
  %129 = icmp eq i64 %128, 67, !dbg !96
  br i1 %129, label %assert_end76, label %assert_fail75, !dbg !96, !prof !17

assert_fail75:                                    ; preds = %assert_end74
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.73, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.53), !dbg !96
  br label %common.ret

assert_end76:                                     ; preds = %assert_end74
  %130 = getelementptr inbounds %1, ptr %matmul.handle, i64 0, i32 6, !dbg !96
  %131 = load i64, ptr %130, align 8, !dbg !96
  %132 = icmp eq i64 %131, 0, !dbg !96
  br i1 %132, label %assert_end78, label %assert_fail77, !dbg !96, !prof !17

assert_fail77:                                    ; preds = %assert_end76
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.74, ptr nonnull @.str.29, ptr nonnull @.str.13, ptr nonnull @.str.76, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !96
  br label %common.ret

assert_end78:                                     ; preds = %assert_end76
  call void @llvm.dbg.declare(metadata ptr %88, metadata !111, metadata !DIExpression()), !dbg !96
  call void @llvm.assume(i1 true) [ "align"(ptr %88, i64 64) ], !dbg !96
  call void @llvm.dbg.declare(metadata ptr %98, metadata !112, metadata !DIExpression()), !dbg !96
  call void @llvm.assume(i1 true) [ "align"(ptr %98, i64 64) ], !dbg !96
  call void @llvm.dbg.declare(metadata ptr %108, metadata !113, metadata !DIExpression()), !dbg !96
  call void @llvm.assume(i1 true) [ "align"(ptr %108, i64 64) ], !dbg !96
  store i32 1, ptr %stack_ffi_any86, align 8, !dbg !96
  %133 = getelementptr inbounds %0, ptr %stack_ffi_any86, i64 0, i32 1, !dbg !96
  store i32 0, ptr %133, align 4, !dbg !96
  %134 = getelementptr inbounds %0, ptr %stack_ffi_any86, i64 0, i32 2, !dbg !96
  store i64 2, ptr %134, align 8, !dbg !96
  %135 = getelementptr inbounds %0, ptr %stack_ffi_any86, i64 1, i32 0, !dbg !96
  store i32 1, ptr %135, align 8, !dbg !96
  %136 = getelementptr inbounds %0, ptr %stack_ffi_any86, i64 1, i32 1, !dbg !96
  store i32 0, ptr %136, align 4, !dbg !96
  %137 = sext i32 %dev_id to i64, !dbg !96
  %138 = getelementptr inbounds %0, ptr %stack_ffi_any86, i64 1, i32 2, !dbg !96
  store i64 %137, ptr %138, align 8, !dbg !96
  %139 = getelementptr inbounds %0, ptr %stack_ffi_any86, i64 2, i32 0, !dbg !96
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(16) %139, i8 0, i64 16, i1 false), !dbg !96
  %140 = load ptr, ptr @__TVMFFIFunctionCall, align 8, !dbg !96, !tbaa !39
  %141 = load ptr, ptr @__TVMFFIHandleInitOnce, align 8, !dbg !96, !tbaa !39
  %142 = tail call i32 %141(ptr nonnull @.tvm_func.__tvm_set_device, ptr nonnull @__tvm_func_handle_init.__tvm_set_device), !dbg !96
  %143 = icmp eq i32 %142, 0, !dbg !96
  br i1 %143, label %call_end, label %common.ret, !dbg !96, !prof !17

call_end:                                         ; preds = %assert_end78
  %144 = load ptr, ptr @.tvm_func.__tvm_set_device, align 8, !dbg !96
  %145 = call i32 %140(ptr %144, ptr nonnull %stack_ffi_any86, i32 2, ptr nonnull %139), !dbg !96
  %146 = icmp eq i32 %145, 0, !dbg !96
  br i1 %146, label %call_end80, label %common.ret, !dbg !96, !prof !17

call_end80:                                       ; preds = %call_end
  %147 = call fastcc i32 @matmul1_compute_(ptr nonnull %88, ptr nonnull %98, ptr nonnull %108, ptr nonnull %stack_ffi_any86), !dbg !96
  br label %common.ret
}

define dllexport i32 @__tvm_ffi_relu(ptr noalias nocapture readnone %self_handle, ptr noalias readonly %args, i32 %num_args, ptr noalias nocapture readnone %result) local_unnamed_addr #0 !dbg !114 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %self_handle, metadata !116, metadata !DIExpression()), !dbg !120
  tail call void @llvm.dbg.value(metadata ptr %args, metadata !117, metadata !DIExpression()), !dbg !120
  tail call void @llvm.dbg.value(metadata i32 %num_args, metadata !118, metadata !DIExpression()), !dbg !120
  tail call void @llvm.dbg.value(metadata ptr %result, metadata !119, metadata !DIExpression()), !dbg !120
  %stack_ffi_any58 = alloca [5 x %0], align 8, !dbg !120
  call void @llvm.dbg.declare(metadata ptr %stack_ffi_any58, metadata !121, metadata !DIExpression()), !dbg !120
  call void @llvm.dbg.declare(metadata ptr %stack_ffi_any58, metadata !121, metadata !DIExpression()), !dbg !120
  %0 = icmp eq i32 %num_args, 2, !dbg !120
  br i1 %0, label %assert_end, label %assert_fail, !dbg !120, !prof !17

common.ret:                                       ; preds = %call_end53, %call_end, %assert_end51, %assert_fail50, %assert_fail48, %assert_fail46, %assert_fail44, %assert_fail42, %assert_fail40, %assert_fail38, %assert_fail36, %assert_fail34, %assert_fail30, %assert_fail28, %assert_fail24, %assert_fail22, %assert_fail20, %assert_fail18, %assert_fail16, %assert_fail14, %assert_fail12, %assert_fail10, %assert_fail5, %assert_fail3, %assert_fail1, %assert_fail
  %common.ret.op = phi i32 [ -1, %assert_fail ], [ -1, %assert_fail1 ], [ -1, %assert_fail3 ], [ -1, %assert_fail5 ], [ -1, %assert_fail10 ], [ -1, %assert_fail12 ], [ -1, %assert_fail14 ], [ -1, %assert_fail16 ], [ -1, %assert_fail18 ], [ -1, %assert_fail20 ], [ -1, %assert_fail22 ], [ -1, %assert_fail24 ], [ -1, %assert_fail28 ], [ -1, %assert_fail30 ], [ -1, %assert_fail34 ], [ -1, %assert_fail36 ], [ -1, %assert_fail38 ], [ -1, %assert_fail40 ], [ -1, %assert_fail42 ], [ -1, %assert_fail44 ], [ -1, %assert_fail46 ], [ -1, %assert_fail48 ], [ -1, %assert_fail50 ], [ %97, %assert_end51 ], [ %100, %call_end ], [ %102, %call_end53 ]
  ret i32 %common.ret.op, !dbg !120

assert_fail:                                      ; preds = %entry
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.1, ptr nonnull @.str.13, ptr nonnull @.str.3, ptr nonnull @.str.4, ptr nonnull @.str.88, ptr nonnull @.str.6), !dbg !120
  br label %common.ret

assert_end:                                       ; preds = %entry
  %.not = icmp eq ptr %args, null, !dbg !120
  br i1 %.not, label %assert_fail1, label %assert_end2, !dbg !120, !prof !18

assert_fail1:                                     ; preds = %assert_end
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 4, ptr nonnull @.str.7, ptr nonnull @.str.4, ptr nonnull @.str.88, ptr nonnull @.str.6, ptr null, ptr null), !dbg !120
  br label %common.ret

assert_end2:                                      ; preds = %assert_end
  %z1.type_index = load i32, ptr %args, align 4, !dbg !120
  call void @llvm.dbg.value(metadata i32 %z1.type_index, metadata !122, metadata !DIExpression()), !dbg !120
  call void @llvm.dbg.value(metadata i32 %z1.type_index, metadata !122, metadata !DIExpression()), !dbg !120
  %z1.type_index.fr = freeze i32 %z1.type_index, !dbg !120
  %1 = icmp sgt i32 %z1.type_index.fr, 63, !dbg !120
  br i1 %1, label %assert_end4, label %switch.early.test, !dbg !120

switch.early.test:                                ; preds = %assert_end2
  switch i32 %z1.type_index.fr, label %assert_fail3 [
    i32 0, label %if_else
    i32 4, label %if_else
    i32 7, label %if_else
  ], !dbg !120

assert_fail3:                                     ; preds = %switch.early.test
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !120
  br label %common.ret

assert_end4:                                      ; preds = %assert_end2
  %2 = icmp eq i32 %z1.type_index.fr, 70, !dbg !120
  br i1 %2, label %if_then, label %if_else, !dbg !120

if_then:                                          ; preds = %assert_end4
  %3 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !120
  %4 = load ptr, ptr %3, align 8, !dbg !120
  %5 = getelementptr inbounds i8, ptr %4, i64 24, !dbg !120
  br label %if_end, !dbg !120

if_else:                                          ; preds = %switch.early.test, %switch.early.test, %switch.early.test, %assert_end4
  %6 = getelementptr inbounds %0, ptr %args, i64 0, i32 2, !dbg !120
  %7 = load ptr, ptr %6, align 8, !dbg !120
  br label %if_end, !dbg !120

if_end:                                           ; preds = %if_else, %if_then
  %z1.handle = phi ptr [ %5, %if_then ], [ %7, %if_else ], !dbg !120
  call void @llvm.dbg.declare(metadata ptr %z1.handle, metadata !123, metadata !DIExpression()), !dbg !120
  call void @llvm.dbg.declare(metadata ptr %z1.handle, metadata !123, metadata !DIExpression()), !dbg !120
  %8 = getelementptr inbounds %0, ptr %args, i64 1, i32 0, !dbg !120
  %compute.type_index = load i32, ptr %8, align 4, !dbg !120
  call void @llvm.dbg.value(metadata i32 %compute.type_index, metadata !124, metadata !DIExpression()), !dbg !120
  call void @llvm.dbg.value(metadata i32 %compute.type_index, metadata !124, metadata !DIExpression()), !dbg !120
  %compute.type_index.fr = freeze i32 %compute.type_index, !dbg !120
  %9 = icmp sgt i32 %compute.type_index.fr, 63, !dbg !120
  br i1 %9, label %assert_end6, label %switch.early.test56, !dbg !120

switch.early.test56:                              ; preds = %if_end
  switch i32 %compute.type_index.fr, label %assert_fail5 [
    i32 0, label %if_else8
    i32 4, label %if_else8
    i32 7, label %if_else8
  ], !dbg !120

assert_fail5:                                     ; preds = %switch.early.test56
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !120
  br label %common.ret

assert_end6:                                      ; preds = %if_end
  %10 = icmp eq i32 %compute.type_index.fr, 70, !dbg !120
  br i1 %10, label %if_then7, label %if_else8, !dbg !120

if_then7:                                         ; preds = %assert_end6
  %11 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !120
  %12 = load ptr, ptr %11, align 8, !dbg !120
  %13 = getelementptr inbounds i8, ptr %12, i64 24, !dbg !120
  br label %if_end9, !dbg !120

if_else8:                                         ; preds = %switch.early.test56, %switch.early.test56, %switch.early.test56, %assert_end6
  %14 = getelementptr inbounds %0, ptr %args, i64 1, i32 2, !dbg !120
  %15 = load ptr, ptr %14, align 8, !dbg !120
  br label %if_end9, !dbg !120

if_end9:                                          ; preds = %if_else8, %if_then7
  %compute.handle = phi ptr [ %13, %if_then7 ], [ %15, %if_else8 ], !dbg !120
  call void @llvm.dbg.declare(metadata ptr %compute.handle, metadata !125, metadata !DIExpression()), !dbg !120
  call void @llvm.dbg.declare(metadata ptr %compute.handle, metadata !125, metadata !DIExpression()), !dbg !120
  %.not59 = icmp eq ptr %z1.handle, null, !dbg !120
  br i1 %.not59, label %assert_fail10, label %assert_end11, !dbg !120, !prof !18

assert_fail10:                                    ; preds = %if_end9
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !120
  br label %common.ret

assert_end11:                                     ; preds = %if_end9
  %16 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 2, !dbg !120
  %17 = load i32, ptr %16, align 4, !dbg !120
  %18 = icmp eq i32 %17, 2, !dbg !120
  br i1 %18, label %assert_end13, label %assert_fail12, !dbg !120, !prof !17

assert_fail12:                                    ; preds = %assert_end11
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.89, ptr nonnull @.str.17, ptr nonnull @.str.9, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !120
  br label %common.ret

assert_end13:                                     ; preds = %assert_end11
  %19 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 3, i32 2, !dbg !120
  %20 = load i16, ptr %19, align 2, !dbg !120
  %21 = icmp eq i16 %20, 1, !dbg !120
  %22 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 3, i32 1, !dbg !120
  %23 = load i8, ptr %22, align 1, !dbg !120
  %24 = icmp eq i8 %23, 32, !dbg !120
  %25 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 3, i32 0, !dbg !120
  %26 = load i8, ptr %25, align 1, !dbg !120
  %27 = icmp eq i8 %26, 2, !dbg !120
  %28 = and i1 %24, %27, !dbg !120
  %29 = and i1 %21, %28, !dbg !120
  br i1 %29, label %assert_end15, label %assert_fail14, !dbg !120, !prof !17

assert_fail14:                                    ; preds = %assert_end13
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.89, ptr nonnull @.str.18, ptr nonnull @.str.9, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !120
  br label %common.ret

assert_end15:                                     ; preds = %assert_end13
  %30 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 4, !dbg !120
  %relu.z1_shape = load ptr, ptr %30, align 8, !dbg !120
  call void @llvm.dbg.declare(metadata ptr %relu.z1_shape, metadata !126, metadata !DIExpression()), !dbg !120
  call void @llvm.dbg.declare(metadata ptr %relu.z1_shape, metadata !126, metadata !DIExpression()), !dbg !120
  %31 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 5, !dbg !120
  %relu.z1_strides = load ptr, ptr %31, align 8, !dbg !120
  call void @llvm.dbg.declare(metadata ptr %relu.z1_strides, metadata !127, metadata !DIExpression()), !dbg !120
  call void @llvm.dbg.declare(metadata ptr %relu.z1_strides, metadata !127, metadata !DIExpression()), !dbg !120
  %32 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 1, i32 0, !dbg !120
  %33 = load i32, ptr %32, align 4, !dbg !120
  %34 = icmp eq i32 %33, 2, !dbg !120
  br i1 %34, label %assert_end17, label %assert_fail16, !dbg !120, !prof !17

assert_fail16:                                    ; preds = %assert_end15
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.89, ptr nonnull @.str.20, ptr nonnull @.str.9, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !120
  br label %common.ret

assert_end17:                                     ; preds = %assert_end15
  %35 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 1, i32 1, !dbg !120
  %dev_id = load i32, ptr %35, align 4, !dbg !120
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !128, metadata !DIExpression()), !dbg !120
  call void @llvm.dbg.value(metadata i32 %dev_id, metadata !128, metadata !DIExpression()), !dbg !120
  %.not60 = icmp eq ptr %compute.handle, null, !dbg !120
  br i1 %.not60, label %assert_fail18, label %assert_end19, !dbg !120, !prof !18

assert_fail18:                                    ; preds = %assert_end17
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str, i32 6, ptr nonnull @.str.8, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.11), !dbg !120
  br label %common.ret

assert_end19:                                     ; preds = %assert_end17
  %36 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 2, !dbg !120
  %37 = load i32, ptr %36, align 4, !dbg !120
  %38 = icmp eq i32 %37, 2, !dbg !120
  br i1 %38, label %assert_end21, label %assert_fail20, !dbg !120, !prof !17

assert_fail20:                                    ; preds = %assert_end19
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.90, ptr nonnull @.str.17, ptr nonnull @.str.12, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.13), !dbg !120
  br label %common.ret

assert_end21:                                     ; preds = %assert_end19
  %39 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 3, i32 2, !dbg !120
  %40 = load i16, ptr %39, align 2, !dbg !120
  %41 = icmp eq i16 %40, 1, !dbg !120
  %42 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 3, i32 1, !dbg !120
  %43 = load i8, ptr %42, align 1, !dbg !120
  %44 = icmp eq i8 %43, 32, !dbg !120
  %45 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 3, i32 0, !dbg !120
  %46 = load i8, ptr %45, align 1, !dbg !120
  %47 = icmp eq i8 %46, 2, !dbg !120
  %48 = and i1 %44, %47, !dbg !120
  %49 = and i1 %41, %48, !dbg !120
  br i1 %49, label %assert_end23, label %assert_fail22, !dbg !120, !prof !17

assert_fail22:                                    ; preds = %assert_end21
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.90, ptr nonnull @.str.18, ptr nonnull @.str.12, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.19), !dbg !120
  br label %common.ret

assert_end23:                                     ; preds = %assert_end21
  %50 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 4, !dbg !120
  %relu.compute_shape = load ptr, ptr %50, align 8, !dbg !120
  call void @llvm.dbg.declare(metadata ptr %relu.compute_shape, metadata !129, metadata !DIExpression()), !dbg !120
  call void @llvm.dbg.declare(metadata ptr %relu.compute_shape, metadata !129, metadata !DIExpression()), !dbg !120
  %51 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 5, !dbg !120
  %relu.compute_strides = load ptr, ptr %51, align 8, !dbg !120
  call void @llvm.dbg.declare(metadata ptr %relu.compute_strides, metadata !130, metadata !DIExpression()), !dbg !120
  call void @llvm.dbg.declare(metadata ptr %relu.compute_strides, metadata !130, metadata !DIExpression()), !dbg !120
  %52 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 1, i32 0, !dbg !120
  %53 = load i32, ptr %52, align 4, !dbg !120
  %54 = icmp eq i32 %53, 2, !dbg !120
  br i1 %54, label %assert_end25, label %assert_fail24, !dbg !120, !prof !17

assert_fail24:                                    ; preds = %assert_end23
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.90, ptr nonnull @.str.20, ptr nonnull @.str.12, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.21), !dbg !120
  br label %common.ret

assert_end25:                                     ; preds = %assert_end23
  %.not61 = icmp eq ptr %relu.z1_strides, null, !dbg !120
  br i1 %.not61, label %if_end27, label %if_then26, !dbg !120, !prof !18

if_then26:                                        ; preds = %assert_end25
  %55 = load i64, ptr %relu.z1_strides, align 8, !dbg !120
  %56 = icmp eq i64 %55, 259, !dbg !120
  %57 = getelementptr inbounds i64, ptr %relu.z1_strides, i64 1, !dbg !120
  %58 = load i64, ptr %57, align 8, !dbg !120
  %59 = icmp eq i64 %58, 1, !dbg !120
  %60 = and i1 %56, %59, !dbg !120
  br i1 %60, label %if_end27, label %assert_fail28, !dbg !120, !prof !17

if_end27:                                         ; preds = %if_then26, %assert_end25
  %61 = load ptr, ptr %z1.handle, align 8, !dbg !120
  %.not62 = icmp eq ptr %61, null, !dbg !120
  br i1 %.not62, label %assert_fail30, label %assert_end31, !dbg !120, !prof !18

assert_fail28:                                    ; preds = %if_then26
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.89, ptr nonnull @.str.24, ptr nonnull @.str.9, ptr nonnull @.str.88, ptr nonnull @.str.25, ptr null), !dbg !120
  br label %common.ret

assert_fail30:                                    ; preds = %if_end27
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.89, ptr nonnull @.str.26, ptr nonnull @.str.9, ptr nonnull @.str.4, ptr nonnull @.str.88, ptr nonnull @.str.27), !dbg !120
  br label %common.ret

assert_end31:                                     ; preds = %if_end27
  %.not63 = icmp eq ptr %relu.compute_strides, null, !dbg !120
  br i1 %.not63, label %if_end33, label %if_then32, !dbg !120, !prof !18

if_then32:                                        ; preds = %assert_end31
  %62 = load i64, ptr %relu.compute_strides, align 8, !dbg !120
  %63 = icmp eq i64 %62, 259, !dbg !120
  %64 = getelementptr inbounds i64, ptr %relu.compute_strides, i64 1, !dbg !120
  %65 = load i64, ptr %64, align 8, !dbg !120
  %66 = icmp eq i64 %65, 1, !dbg !120
  %67 = and i1 %63, %66, !dbg !120
  br i1 %67, label %if_end33, label %assert_fail34, !dbg !120, !prof !17

if_end33:                                         ; preds = %if_then32, %assert_end31
  %68 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 1, i32 1, !dbg !120
  %69 = load i32, ptr %68, align 4, !dbg !120
  %70 = icmp eq i32 %dev_id, %69, !dbg !120
  br i1 %70, label %assert_end37, label %assert_fail36, !dbg !120, !prof !17

assert_fail34:                                    ; preds = %if_then32
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 7, ptr nonnull @.str.15, ptr nonnull @.str.90, ptr nonnull @.str.24, ptr nonnull @.str.12, ptr nonnull @.str.88, ptr nonnull @.str.25, ptr null), !dbg !120
  br label %common.ret

assert_fail36:                                    ; preds = %if_end33
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.15, ptr nonnull @.str.91, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.88, ptr nonnull @.str.30, ptr nonnull @.str.92), !dbg !120
  br label %common.ret

assert_end37:                                     ; preds = %if_end33
  %71 = load ptr, ptr %compute.handle, align 8, !dbg !120
  %.not64 = icmp eq ptr %71, null, !dbg !120
  br i1 %.not64, label %assert_fail38, label %assert_end39, !dbg !120, !prof !18

assert_fail38:                                    ; preds = %assert_end37
  tail call fastcc void @__tvm_set_raised_6(ptr nonnull @.str.14, i32 6, ptr nonnull @.str.90, ptr nonnull @.str.26, ptr nonnull @.str.12, ptr nonnull @.str.4, ptr nonnull @.str.88, ptr nonnull @.str.27), !dbg !120
  br label %common.ret

assert_end39:                                     ; preds = %assert_end37
  %72 = load i64, ptr %relu.z1_shape, align 8, !dbg !120
  %73 = icmp eq i64 %72, 37, !dbg !120
  br i1 %73, label %assert_end41, label %assert_fail40, !dbg !120, !prof !17

assert_fail40:                                    ; preds = %assert_end39
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.93, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !120
  br label %common.ret

assert_end41:                                     ; preds = %assert_end39
  %74 = getelementptr inbounds i64, ptr %relu.z1_shape, i64 1, !dbg !120
  %75 = load i64, ptr %74, align 8, !dbg !120
  %76 = icmp eq i64 %75, 259, !dbg !120
  br i1 %76, label %assert_end43, label %assert_fail42, !dbg !120, !prof !17

assert_fail42:                                    ; preds = %assert_end41
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.94, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.37), !dbg !120
  br label %common.ret

assert_end43:                                     ; preds = %assert_end41
  %77 = getelementptr inbounds %1, ptr %z1.handle, i64 0, i32 6, !dbg !120
  %78 = load i64, ptr %77, align 8, !dbg !120
  %79 = icmp eq i64 %78, 0, !dbg !120
  br i1 %79, label %assert_end45, label %assert_fail44, !dbg !120, !prof !17

assert_fail44:                                    ; preds = %assert_end43
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.95, ptr nonnull @.str.29, ptr nonnull @.str.9, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !120
  br label %common.ret

assert_end45:                                     ; preds = %assert_end43
  %80 = load i64, ptr %relu.compute_shape, align 8, !dbg !120
  %81 = icmp eq i64 %80, 37, !dbg !120
  br i1 %81, label %assert_end47, label %assert_fail46, !dbg !120, !prof !17

assert_fail46:                                    ; preds = %assert_end45
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.96, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.35), !dbg !120
  br label %common.ret

assert_end47:                                     ; preds = %assert_end45
  %82 = getelementptr inbounds i64, ptr %relu.compute_shape, i64 1, !dbg !120
  %83 = load i64, ptr %82, align 8, !dbg !120
  %84 = icmp eq i64 %83, 259, !dbg !120
  br i1 %84, label %assert_end49, label %assert_fail48, !dbg !120, !prof !17

assert_fail48:                                    ; preds = %assert_end47
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.97, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.37), !dbg !120
  br label %common.ret

assert_end49:                                     ; preds = %assert_end47
  %85 = getelementptr inbounds %1, ptr %compute.handle, i64 0, i32 6, !dbg !120
  %86 = load i64, ptr %85, align 8, !dbg !120
  %87 = icmp eq i64 %86, 0, !dbg !120
  br i1 %87, label %assert_end51, label %assert_fail50, !dbg !120, !prof !17

assert_fail50:                                    ; preds = %assert_end49
  tail call fastcc void @__tvm_set_raised_12(ptr nonnull @.str.14, i32 8, ptr nonnull @.str.33, ptr nonnull @.str.98, ptr nonnull @.str.29, ptr nonnull @.str.12, ptr nonnull @.str.88, ptr nonnull @.str.10, ptr nonnull @.str.9), !dbg !120
  br label %common.ret

assert_end51:                                     ; preds = %assert_end49
  call void @llvm.dbg.declare(metadata ptr %61, metadata !131, metadata !DIExpression()), !dbg !120
  call void @llvm.assume(i1 true) [ "align"(ptr %61, i64 64) ], !dbg !120
  call void @llvm.dbg.declare(metadata ptr %71, metadata !132, metadata !DIExpression()), !dbg !120
  call void @llvm.assume(i1 true) [ "align"(ptr %71, i64 64) ], !dbg !120
  store i32 1, ptr %stack_ffi_any58, align 8, !dbg !120
  %88 = getelementptr inbounds %0, ptr %stack_ffi_any58, i64 0, i32 1, !dbg !120
  store i32 0, ptr %88, align 4, !dbg !120
  %89 = getelementptr inbounds %0, ptr %stack_ffi_any58, i64 0, i32 2, !dbg !120
  store i64 2, ptr %89, align 8, !dbg !120
  %90 = getelementptr inbounds %0, ptr %stack_ffi_any58, i64 1, i32 0, !dbg !120
  store i32 1, ptr %90, align 8, !dbg !120
  %91 = getelementptr inbounds %0, ptr %stack_ffi_any58, i64 1, i32 1, !dbg !120
  store i32 0, ptr %91, align 4, !dbg !120
  %92 = sext i32 %dev_id to i64, !dbg !120
  %93 = getelementptr inbounds %0, ptr %stack_ffi_any58, i64 1, i32 2, !dbg !120
  store i64 %92, ptr %93, align 8, !dbg !120
  %94 = getelementptr inbounds %0, ptr %stack_ffi_any58, i64 2, i32 0, !dbg !120
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 8 dereferenceable(16) %94, i8 0, i64 16, i1 false), !dbg !120
  %95 = load ptr, ptr @__TVMFFIFunctionCall, align 8, !dbg !120, !tbaa !39
  %96 = load ptr, ptr @__TVMFFIHandleInitOnce, align 8, !dbg !120, !tbaa !39
  %97 = tail call i32 %96(ptr nonnull @.tvm_func.__tvm_set_device, ptr nonnull @__tvm_func_handle_init.__tvm_set_device), !dbg !120
  %98 = icmp eq i32 %97, 0, !dbg !120
  br i1 %98, label %call_end, label %common.ret, !dbg !120, !prof !17

call_end:                                         ; preds = %assert_end51
  %99 = load ptr, ptr @.tvm_func.__tvm_set_device, align 8, !dbg !120
  %100 = call i32 %95(ptr %99, ptr nonnull %stack_ffi_any58, i32 2, ptr nonnull %94), !dbg !120
  %101 = icmp eq i32 %100, 0, !dbg !120
  br i1 %101, label %call_end53, label %common.ret, !dbg !120, !prof !17

call_end53:                                       ; preds = %call_end
  %102 = call fastcc i32 @relu_compute_(ptr nonnull %61, ptr nonnull %71, ptr nonnull %stack_ffi_any58), !dbg !120
  br label %common.ret
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare void @llvm.dbg.declare(metadata, metadata, metadata) #1

; Function Attrs: noinline
define internal fastcc void @__tvm_set_raised_6(ptr %0, i32 %1, ptr %2, ptr %3, ptr %4, ptr %5, ptr %6, ptr %7) unnamed_addr #2 {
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
declare void @llvm.dbg.value(metadata, metadata, metadata) #1

; Function Attrs: noinline
define internal fastcc void @__tvm_set_raised_12(ptr %0, i32 %1, ptr %2, ptr %3, ptr %4, ptr %5, ptr %6, ptr %7, ptr %8) unnamed_addr #2 {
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

define internal i32 @__tvm_func_handle_init.__tvm_set_device(ptr %0) #0 {
entry:
  %1 = load ptr, ptr @__tvm_ffi__library_ctx, align 8, !dbg !15
  %2 = load ptr, ptr @__TVMFFIEnvModLookupFromImports, align 8, !dbg !15, !tbaa !39
  %3 = tail call i32 %2(ptr %1, ptr nonnull @.str.44, ptr %0), !dbg !15
  ret i32 %3, !dbg !15
}

; Function Attrs: noinline
define internal fastcc i32 @add_compute_(ptr noalias align 64 %a1, ptr noalias align 64 %b1, ptr noalias align 64 %T_add, ptr noalias %stack_ffi_any) unnamed_addr #4 !dbg !133 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %a1, metadata !137, metadata !DIExpression()), !dbg !141
  tail call void @llvm.dbg.value(metadata ptr %b1, metadata !138, metadata !DIExpression()), !dbg !141
  tail call void @llvm.dbg.value(metadata ptr %T_add, metadata !139, metadata !DIExpression()), !dbg !141
  tail call void @llvm.dbg.value(metadata ptr %stack_ffi_any, metadata !140, metadata !DIExpression()), !dbg !141
  call void @llvm.dbg.declare(metadata ptr %a1, metadata !142, metadata !DIExpression()), !dbg !141
  call void @llvm.assume(i1 true) [ "align"(ptr %a1, i64 64) ], !dbg !141
  call void @llvm.dbg.declare(metadata ptr %b1, metadata !143, metadata !DIExpression()), !dbg !141
  call void @llvm.assume(i1 true) [ "align"(ptr %b1, i64 64) ], !dbg !141
  call void @llvm.dbg.declare(metadata ptr %T_add, metadata !144, metadata !DIExpression()), !dbg !141
  call void @llvm.assume(i1 true) [ "align"(ptr %T_add, i64 64) ], !dbg !141
  %0 = icmp eq ptr %T_add, null, !dbg !141
  %. = select i1 %0, i32 0, i32 4, !dbg !141
  store i32 %., ptr %stack_ffi_any, align 4, !dbg !141
  %1 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 0, i32 1, !dbg !141
  store i32 0, ptr %1, align 4, !dbg !141
  %2 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 0, i32 2, !dbg !141
  store ptr %T_add, ptr %2, align 8, !dbg !141
  %3 = icmp eq ptr %a1, null, !dbg !141
  %spec.select = select i1 %3, i32 0, i32 4, !dbg !141
  %4 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 0, !dbg !141
  store i32 %spec.select, ptr %4, align 4, !dbg !141
  %5 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 1, !dbg !141
  store i32 0, ptr %5, align 4, !dbg !141
  %6 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 2, !dbg !141
  store ptr %a1, ptr %6, align 8, !dbg !141
  %7 = icmp eq ptr %b1, null, !dbg !141
  %.sink9 = select i1 %7, i32 0, i32 4, !dbg !141
  %8 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 0, !dbg !141
  store i32 %.sink9, ptr %8, align 4, !dbg !141
  %9 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 1, !dbg !141
  store i32 0, ptr %9, align 4, !dbg !141
  %10 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 2, !dbg !141
  store ptr %b1, ptr %10, align 8, !dbg !141
  %11 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 0, !dbg !141
  store i32 1, ptr %11, align 4, !dbg !141
  %12 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 1, !dbg !141
  store i32 0, ptr %12, align 4, !dbg !141
  %13 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 2, !dbg !141
  store i64 10, ptr %13, align 8, !dbg !141
  %14 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 4, i32 0, !dbg !141
  store i32 1, ptr %14, align 4, !dbg !141
  %15 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 4, i32 1, !dbg !141
  store i32 0, ptr %15, align 4, !dbg !141
  %16 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 4, i32 2, !dbg !141
  store i64 1024, ptr %16, align 8, !dbg !141
  %17 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 5, i32 0, !dbg !141
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 4 dereferenceable(16) %17, i8 0, i64 16, i1 false), !dbg !141
  %18 = load ptr, ptr @__TVMFFIFunctionCall, align 8, !dbg !141, !tbaa !39
  %19 = load ptr, ptr @__TVMFFIHandleInitOnce, align 8, !dbg !141, !tbaa !39
  %20 = tail call i32 %19(ptr nonnull @.tvm_func.add_kernel, ptr nonnull @__tvm_func_handle_init.add_kernel), !dbg !141
  %21 = icmp eq i32 %20, 0, !dbg !141
  br i1 %21, label %call_end, label %common.ret, !dbg !141, !prof !17

common.ret:                                       ; preds = %call_end, %entry
  %common.ret.op = phi i32 [ %20, %entry ], [ %23, %call_end ]
  ret i32 %common.ret.op, !dbg !141

call_end:                                         ; preds = %entry
  %22 = load ptr, ptr @.tvm_func.add_kernel, align 8, !dbg !141
  %23 = tail call i32 %18(ptr %22, ptr nonnull %stack_ffi_any, i32 5, ptr nonnull %17), !dbg !141
  br label %common.ret, !dbg !141
}

define internal i32 @__tvm_func_handle_init.add_kernel(ptr %0) #0 {
entry:
  %1 = load ptr, ptr @__tvm_ffi__library_ctx, align 8, !dbg !141
  %2 = load ptr, ptr @__TVMFFIEnvModLookupFromImports, align 8, !dbg !141, !tbaa !39
  %3 = tail call i32 %2(ptr %1, ptr nonnull @.str.45, ptr %0), !dbg !141
  ret i32 %3, !dbg !141
}

; Function Attrs: noinline
define internal fastcc i32 @add1_compute_(ptr noalias align 64 %a2, ptr noalias align 64 %b2, ptr noalias align 64 %T_add, ptr noalias %stack_ffi_any) unnamed_addr #4 !dbg !145 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %a2, metadata !147, metadata !DIExpression()), !dbg !151
  tail call void @llvm.dbg.value(metadata ptr %b2, metadata !148, metadata !DIExpression()), !dbg !151
  tail call void @llvm.dbg.value(metadata ptr %T_add, metadata !149, metadata !DIExpression()), !dbg !151
  tail call void @llvm.dbg.value(metadata ptr %stack_ffi_any, metadata !150, metadata !DIExpression()), !dbg !151
  call void @llvm.dbg.declare(metadata ptr %a2, metadata !152, metadata !DIExpression()), !dbg !151
  call void @llvm.assume(i1 true) [ "align"(ptr %a2, i64 64) ], !dbg !151
  call void @llvm.dbg.declare(metadata ptr %b2, metadata !153, metadata !DIExpression()), !dbg !151
  call void @llvm.assume(i1 true) [ "align"(ptr %b2, i64 64) ], !dbg !151
  call void @llvm.dbg.declare(metadata ptr %T_add, metadata !154, metadata !DIExpression()), !dbg !151
  call void @llvm.assume(i1 true) [ "align"(ptr %T_add, i64 64) ], !dbg !151
  %0 = icmp eq ptr %T_add, null, !dbg !151
  %. = select i1 %0, i32 0, i32 4, !dbg !151
  store i32 %., ptr %stack_ffi_any, align 4, !dbg !151
  %1 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 0, i32 1, !dbg !151
  store i32 0, ptr %1, align 4, !dbg !151
  %2 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 0, i32 2, !dbg !151
  store ptr %T_add, ptr %2, align 8, !dbg !151
  %3 = icmp eq ptr %a2, null, !dbg !151
  %spec.select = select i1 %3, i32 0, i32 4, !dbg !151
  %4 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 0, !dbg !151
  store i32 %spec.select, ptr %4, align 4, !dbg !151
  %5 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 1, !dbg !151
  store i32 0, ptr %5, align 4, !dbg !151
  %6 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 2, !dbg !151
  store ptr %a2, ptr %6, align 8, !dbg !151
  %7 = icmp eq ptr %b2, null, !dbg !151
  %.sink9 = select i1 %7, i32 0, i32 4, !dbg !151
  %8 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 0, !dbg !151
  store i32 %.sink9, ptr %8, align 4, !dbg !151
  %9 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 1, !dbg !151
  store i32 0, ptr %9, align 4, !dbg !151
  %10 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 2, !dbg !151
  store ptr %b2, ptr %10, align 8, !dbg !151
  %11 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 0, !dbg !151
  store i32 1, ptr %11, align 4, !dbg !151
  %12 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 1, !dbg !151
  store i32 0, ptr %12, align 4, !dbg !151
  %13 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 2, !dbg !151
  store i64 3, ptr %13, align 8, !dbg !151
  %14 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 4, i32 0, !dbg !151
  store i32 1, ptr %14, align 4, !dbg !151
  %15 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 4, i32 1, !dbg !151
  store i32 0, ptr %15, align 4, !dbg !151
  %16 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 4, i32 2, !dbg !151
  store i64 1024, ptr %16, align 8, !dbg !151
  %17 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 5, i32 0, !dbg !151
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 4 dereferenceable(16) %17, i8 0, i64 16, i1 false), !dbg !151
  %18 = load ptr, ptr @__TVMFFIFunctionCall, align 8, !dbg !151, !tbaa !39
  %19 = load ptr, ptr @__TVMFFIHandleInitOnce, align 8, !dbg !151, !tbaa !39
  %20 = tail call i32 %19(ptr nonnull @.tvm_func.add1_kernel, ptr nonnull @__tvm_func_handle_init.add1_kernel), !dbg !151
  %21 = icmp eq i32 %20, 0, !dbg !151
  br i1 %21, label %call_end, label %common.ret, !dbg !151, !prof !17

common.ret:                                       ; preds = %call_end, %entry
  %common.ret.op = phi i32 [ %20, %entry ], [ %23, %call_end ]
  ret i32 %common.ret.op, !dbg !151

call_end:                                         ; preds = %entry
  %22 = load ptr, ptr @.tvm_func.add1_kernel, align 8, !dbg !151
  %23 = tail call i32 %18(ptr %22, ptr nonnull %stack_ffi_any, i32 5, ptr nonnull %17), !dbg !151
  br label %common.ret, !dbg !151
}

define internal i32 @__tvm_func_handle_init.add1_kernel(ptr %0) #0 {
entry:
  %1 = load ptr, ptr @__tvm_ffi__library_ctx, align 8, !dbg !151
  %2 = load ptr, ptr @__TVMFFIEnvModLookupFromImports, align 8, !dbg !151, !tbaa !39
  %3 = tail call i32 %2(ptr %1, ptr nonnull @.str.57, ptr %0), !dbg !151
  ret i32 %3, !dbg !151
}

; Function Attrs: noinline
define internal fastcc i32 @matmul_compute_(ptr noalias align 64 %x, ptr noalias align 64 %w1, ptr noalias align 64 %matmul, ptr noalias %stack_ffi_any) unnamed_addr #4 !dbg !155 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %x, metadata !157, metadata !DIExpression()), !dbg !161
  tail call void @llvm.dbg.value(metadata ptr %w1, metadata !158, metadata !DIExpression()), !dbg !161
  tail call void @llvm.dbg.value(metadata ptr %matmul, metadata !159, metadata !DIExpression()), !dbg !161
  tail call void @llvm.dbg.value(metadata ptr %stack_ffi_any, metadata !160, metadata !DIExpression()), !dbg !161
  call void @llvm.dbg.declare(metadata ptr %x, metadata !162, metadata !DIExpression()), !dbg !161
  call void @llvm.assume(i1 true) [ "align"(ptr %x, i64 64) ], !dbg !161
  call void @llvm.dbg.declare(metadata ptr %w1, metadata !163, metadata !DIExpression()), !dbg !161
  call void @llvm.assume(i1 true) [ "align"(ptr %w1, i64 64) ], !dbg !161
  call void @llvm.dbg.declare(metadata ptr %matmul, metadata !164, metadata !DIExpression()), !dbg !161
  call void @llvm.assume(i1 true) [ "align"(ptr %matmul, i64 64) ], !dbg !161
  %0 = icmp eq ptr %matmul, null, !dbg !161
  %. = select i1 %0, i32 0, i32 4, !dbg !161
  store i32 %., ptr %stack_ffi_any, align 4, !dbg !161
  %1 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 0, i32 1, !dbg !161
  store i32 0, ptr %1, align 4, !dbg !161
  %2 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 0, i32 2, !dbg !161
  store ptr %matmul, ptr %2, align 8, !dbg !161
  %3 = icmp eq ptr %w1, null, !dbg !161
  %spec.select = select i1 %3, i32 0, i32 4, !dbg !161
  %4 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 0, !dbg !161
  store i32 %spec.select, ptr %4, align 4, !dbg !161
  %5 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 1, !dbg !161
  store i32 0, ptr %5, align 4, !dbg !161
  %6 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 2, !dbg !161
  store ptr %w1, ptr %6, align 8, !dbg !161
  %7 = icmp eq ptr %x, null, !dbg !161
  %.sink9 = select i1 %7, i32 0, i32 4, !dbg !161
  %8 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 0, !dbg !161
  store i32 %.sink9, ptr %8, align 4, !dbg !161
  %9 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 1, !dbg !161
  store i32 0, ptr %9, align 4, !dbg !161
  %10 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 2, !dbg !161
  store ptr %x, ptr %10, align 8, !dbg !161
  %11 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 0, !dbg !161
  store i32 1, ptr %11, align 4, !dbg !161
  %12 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 1, !dbg !161
  store i32 0, ptr %12, align 4, !dbg !161
  %13 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 2, !dbg !161
  store i64 10, ptr %13, align 8, !dbg !161
  %14 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 4, i32 0, !dbg !161
  store i32 1, ptr %14, align 4, !dbg !161
  %15 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 4, i32 1, !dbg !161
  store i32 0, ptr %15, align 4, !dbg !161
  %16 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 4, i32 2, !dbg !161
  store i64 1024, ptr %16, align 8, !dbg !161
  %17 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 5, i32 0, !dbg !161
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 4 dereferenceable(16) %17, i8 0, i64 16, i1 false), !dbg !161
  %18 = load ptr, ptr @__TVMFFIFunctionCall, align 8, !dbg !161, !tbaa !39
  %19 = load ptr, ptr @__TVMFFIHandleInitOnce, align 8, !dbg !161, !tbaa !39
  %20 = tail call i32 %19(ptr nonnull @.tvm_func.matmul_kernel, ptr nonnull @__tvm_func_handle_init.matmul_kernel), !dbg !161
  %21 = icmp eq i32 %20, 0, !dbg !161
  br i1 %21, label %call_end, label %common.ret, !dbg !161, !prof !17

common.ret:                                       ; preds = %call_end, %entry
  %common.ret.op = phi i32 [ %20, %entry ], [ %23, %call_end ]
  ret i32 %common.ret.op, !dbg !161

call_end:                                         ; preds = %entry
  %22 = load ptr, ptr @.tvm_func.matmul_kernel, align 8, !dbg !161
  %23 = tail call i32 %18(ptr %22, ptr nonnull %stack_ffi_any, i32 5, ptr nonnull %17), !dbg !161
  br label %common.ret, !dbg !161
}

define internal i32 @__tvm_func_handle_init.matmul_kernel(ptr %0) #0 {
entry:
  %1 = load ptr, ptr @__tvm_ffi__library_ctx, align 8, !dbg !161
  %2 = load ptr, ptr @__TVMFFIEnvModLookupFromImports, align 8, !dbg !161, !tbaa !39
  %3 = tail call i32 %2(ptr %1, ptr nonnull @.str.75, ptr %0), !dbg !161
  ret i32 %3, !dbg !161
}

; Function Attrs: noinline
define internal fastcc i32 @matmul1_compute_(ptr noalias align 64 %h, ptr noalias align 64 %w2, ptr noalias align 64 %matmul, ptr noalias %stack_ffi_any) unnamed_addr #4 !dbg !165 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %h, metadata !167, metadata !DIExpression()), !dbg !171
  tail call void @llvm.dbg.value(metadata ptr %w2, metadata !168, metadata !DIExpression()), !dbg !171
  tail call void @llvm.dbg.value(metadata ptr %matmul, metadata !169, metadata !DIExpression()), !dbg !171
  tail call void @llvm.dbg.value(metadata ptr %stack_ffi_any, metadata !170, metadata !DIExpression()), !dbg !171
  call void @llvm.dbg.declare(metadata ptr %h, metadata !172, metadata !DIExpression()), !dbg !171
  call void @llvm.assume(i1 true) [ "align"(ptr %h, i64 64) ], !dbg !171
  call void @llvm.dbg.declare(metadata ptr %w2, metadata !173, metadata !DIExpression()), !dbg !171
  call void @llvm.assume(i1 true) [ "align"(ptr %w2, i64 64) ], !dbg !171
  call void @llvm.dbg.declare(metadata ptr %matmul, metadata !174, metadata !DIExpression()), !dbg !171
  call void @llvm.assume(i1 true) [ "align"(ptr %matmul, i64 64) ], !dbg !171
  %0 = icmp eq ptr %h, null, !dbg !171
  %. = select i1 %0, i32 0, i32 4, !dbg !171
  store i32 %., ptr %stack_ffi_any, align 4, !dbg !171
  %1 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 0, i32 1, !dbg !171
  store i32 0, ptr %1, align 4, !dbg !171
  %2 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 0, i32 2, !dbg !171
  store ptr %h, ptr %2, align 8, !dbg !171
  %3 = icmp eq ptr %matmul, null, !dbg !171
  %spec.select = select i1 %3, i32 0, i32 4, !dbg !171
  %4 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 0, !dbg !171
  store i32 %spec.select, ptr %4, align 4, !dbg !171
  %5 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 1, !dbg !171
  store i32 0, ptr %5, align 4, !dbg !171
  %6 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 2, !dbg !171
  store ptr %matmul, ptr %6, align 8, !dbg !171
  %7 = icmp eq ptr %w2, null, !dbg !171
  %.sink9 = select i1 %7, i32 0, i32 4, !dbg !171
  %8 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 0, !dbg !171
  store i32 %.sink9, ptr %8, align 4, !dbg !171
  %9 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 1, !dbg !171
  store i32 0, ptr %9, align 4, !dbg !171
  %10 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 2, !dbg !171
  store ptr %w2, ptr %10, align 8, !dbg !171
  %11 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 0, !dbg !171
  store i32 1, ptr %11, align 4, !dbg !171
  %12 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 1, !dbg !171
  store i32 0, ptr %12, align 4, !dbg !171
  %13 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 2, !dbg !171
  store i64 3, ptr %13, align 8, !dbg !171
  %14 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 4, i32 0, !dbg !171
  store i32 1, ptr %14, align 4, !dbg !171
  %15 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 4, i32 1, !dbg !171
  store i32 0, ptr %15, align 4, !dbg !171
  %16 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 4, i32 2, !dbg !171
  store i64 1024, ptr %16, align 8, !dbg !171
  %17 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 5, i32 0, !dbg !171
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 4 dereferenceable(16) %17, i8 0, i64 16, i1 false), !dbg !171
  %18 = load ptr, ptr @__TVMFFIFunctionCall, align 8, !dbg !171, !tbaa !39
  %19 = load ptr, ptr @__TVMFFIHandleInitOnce, align 8, !dbg !171, !tbaa !39
  %20 = tail call i32 %19(ptr nonnull @.tvm_func.matmul1_kernel, ptr nonnull @__tvm_func_handle_init.matmul1_kernel), !dbg !171
  %21 = icmp eq i32 %20, 0, !dbg !171
  br i1 %21, label %call_end, label %common.ret, !dbg !171, !prof !17

common.ret:                                       ; preds = %call_end, %entry
  %common.ret.op = phi i32 [ %20, %entry ], [ %23, %call_end ]
  ret i32 %common.ret.op, !dbg !171

call_end:                                         ; preds = %entry
  %22 = load ptr, ptr @.tvm_func.matmul1_kernel, align 8, !dbg !171
  %23 = tail call i32 %18(ptr %22, ptr nonnull %stack_ffi_any, i32 5, ptr nonnull %17), !dbg !171
  br label %common.ret, !dbg !171
}

define internal i32 @__tvm_func_handle_init.matmul1_kernel(ptr %0) #0 {
entry:
  %1 = load ptr, ptr @__tvm_ffi__library_ctx, align 8, !dbg !171
  %2 = load ptr, ptr @__TVMFFIEnvModLookupFromImports, align 8, !dbg !171, !tbaa !39
  %3 = tail call i32 %2(ptr %1, ptr nonnull @.str.87, ptr %0), !dbg !171
  ret i32 %3, !dbg !171
}

; Function Attrs: noinline
define internal fastcc i32 @relu_compute_(ptr noalias align 64 %z1, ptr noalias align 64 %compute, ptr noalias %stack_ffi_any) unnamed_addr #4 !dbg !175 {
entry:
  tail call void @llvm.dbg.value(metadata ptr %z1, metadata !179, metadata !DIExpression()), !dbg !182
  tail call void @llvm.dbg.value(metadata ptr %compute, metadata !180, metadata !DIExpression()), !dbg !182
  tail call void @llvm.dbg.value(metadata ptr %stack_ffi_any, metadata !181, metadata !DIExpression()), !dbg !182
  call void @llvm.dbg.declare(metadata ptr %z1, metadata !183, metadata !DIExpression()), !dbg !182
  call void @llvm.assume(i1 true) [ "align"(ptr %z1, i64 64) ], !dbg !182
  call void @llvm.dbg.declare(metadata ptr %compute, metadata !184, metadata !DIExpression()), !dbg !182
  call void @llvm.assume(i1 true) [ "align"(ptr %compute, i64 64) ], !dbg !182
  %0 = icmp eq ptr %compute, null, !dbg !182
  %. = select i1 %0, i32 0, i32 4, !dbg !182
  store i32 %., ptr %stack_ffi_any, align 4, !dbg !182
  %1 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 0, i32 1, !dbg !182
  store i32 0, ptr %1, align 4, !dbg !182
  %2 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 0, i32 2, !dbg !182
  store ptr %compute, ptr %2, align 8, !dbg !182
  %3 = icmp eq ptr %z1, null, !dbg !182
  %spec.select = select i1 %3, i32 0, i32 4, !dbg !182
  %4 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 0, !dbg !182
  store i32 %spec.select, ptr %4, align 4, !dbg !182
  %5 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 1, !dbg !182
  store i32 0, ptr %5, align 4, !dbg !182
  %6 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 1, i32 2, !dbg !182
  store ptr %z1, ptr %6, align 8, !dbg !182
  %7 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 0, !dbg !182
  store i32 1, ptr %7, align 4, !dbg !182
  %8 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 1, !dbg !182
  store i32 0, ptr %8, align 4, !dbg !182
  %9 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 2, i32 2, !dbg !182
  store i64 10, ptr %9, align 8, !dbg !182
  %10 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 0, !dbg !182
  store i32 1, ptr %10, align 4, !dbg !182
  %11 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 1, !dbg !182
  store i32 0, ptr %11, align 4, !dbg !182
  %12 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 3, i32 2, !dbg !182
  store i64 1024, ptr %12, align 8, !dbg !182
  %13 = getelementptr inbounds %0, ptr %stack_ffi_any, i64 4, i32 0, !dbg !182
  tail call void @llvm.memset.p0.i64(ptr noundef nonnull align 4 dereferenceable(16) %13, i8 0, i64 16, i1 false), !dbg !182
  %14 = load ptr, ptr @__TVMFFIFunctionCall, align 8, !dbg !182, !tbaa !39
  %15 = load ptr, ptr @__TVMFFIHandleInitOnce, align 8, !dbg !182, !tbaa !39
  %16 = tail call i32 %15(ptr nonnull @.tvm_func.relu_kernel, ptr nonnull @__tvm_func_handle_init.relu_kernel), !dbg !182
  %17 = icmp eq i32 %16, 0, !dbg !182
  br i1 %17, label %call_end, label %common.ret, !dbg !182, !prof !17

common.ret:                                       ; preds = %call_end, %entry
  %common.ret.op = phi i32 [ %16, %entry ], [ %19, %call_end ]
  ret i32 %common.ret.op, !dbg !182

call_end:                                         ; preds = %entry
  %18 = load ptr, ptr @.tvm_func.relu_kernel, align 8, !dbg !182
  %19 = tail call i32 %14(ptr %18, ptr nonnull %stack_ffi_any, i32 4, ptr nonnull %13), !dbg !182
  br label %common.ret, !dbg !182
}

define internal i32 @__tvm_func_handle_init.relu_kernel(ptr %0) #0 {
entry:
  %1 = load ptr, ptr @__tvm_ffi__library_ctx, align 8, !dbg !182
  %2 = load ptr, ptr @__TVMFFIEnvModLookupFromImports, align 8, !dbg !182, !tbaa !39
  %3 = tail call i32 %2(ptr %1, ptr nonnull @.str.99, ptr %0), !dbg !182
  ret i32 %3, !dbg !182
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

attributes #0 = { "target-cpu"="generic" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { noinline }
attributes #3 = { mustprogress nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: write) }
attributes #4 = { noinline "target-cpu"="generic" }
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
!16 = !DILocalVariable(name: "stack_ffi_any", scope: !5, file: !1, type: !9)
!17 = !{!"branch_weights", i32 1048576, i32 1}
!18 = !{!"branch_weights", i32 1, i32 1048576}
!19 = !DILocalVariable(name: "a1.type_index", scope: !5, file: !1, type: !8)
!20 = !DILocalVariable(name: "a1.handle", scope: !5, file: !1, type: !9)
!21 = !DILocalVariable(name: "b1.type_index", scope: !5, file: !1, type: !8)
!22 = !DILocalVariable(name: "b1.handle", scope: !5, file: !1, type: !9)
!23 = !DILocalVariable(name: "T_add.type_index", scope: !5, file: !1, type: !8)
!24 = !DILocalVariable(name: "T_add.handle", scope: !5, file: !1, type: !9)
!25 = !DILocalVariable(name: "add.a1_shape", scope: !5, file: !1, type: !26)
!26 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !27)
!27 = !DIBasicType(name: "int64", size: 64, encoding: DW_ATE_signed)
!28 = !DILocalVariable(name: "add.a1_strides", scope: !5, file: !1, type: !26)
!29 = !DILocalVariable(name: "dev_id", scope: !5, file: !1, type: !8)
!30 = !DILocalVariable(name: "add.b1_shape", scope: !5, file: !1, type: !26)
!31 = !DILocalVariable(name: "add.b1_strides", scope: !5, file: !1, type: !26)
!32 = !DILocalVariable(name: "add.T_add_shape", scope: !5, file: !1, type: !26)
!33 = !DILocalVariable(name: "add.T_add_strides", scope: !5, file: !1, type: !26)
!34 = !DILocalVariable(name: "a1", scope: !5, file: !1, type: !35)
!35 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !36)
!36 = !DIBasicType(name: "float32", size: 32, encoding: DW_ATE_float)
!37 = !DILocalVariable(name: "b1", scope: !5, file: !1, type: !35)
!38 = !DILocalVariable(name: "T_add", scope: !5, file: !1, type: !35)
!39 = !{!40, !40, i64 0}
!40 = !{!"ctx_ptr", !41, i64 0}
!41 = !{!"tvm-tbaa"}
!42 = distinct !DISubprogram(name: "__tvm_ffi_add1", scope: !1, file: !1, type: !6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !43)
!43 = !{!44, !45, !46, !47}
!44 = !DILocalVariable(name: "self_handle", arg: 1, scope: !42, file: !1, type: !9)
!45 = !DILocalVariable(name: "args", arg: 2, scope: !42, file: !1, type: !9)
!46 = !DILocalVariable(name: "num_args", arg: 3, scope: !42, file: !1, type: !8)
!47 = !DILocalVariable(name: "result", arg: 4, scope: !42, file: !1, type: !9)
!48 = !DILocation(line: 0, scope: !42)
!49 = !DILocalVariable(name: "stack_ffi_any", scope: !42, file: !1, type: !9)
!50 = !DILocalVariable(name: "a2.type_index", scope: !42, file: !1, type: !8)
!51 = !DILocalVariable(name: "a2.handle", scope: !42, file: !1, type: !9)
!52 = !DILocalVariable(name: "b2.type_index", scope: !42, file: !1, type: !8)
!53 = !DILocalVariable(name: "b2.handle", scope: !42, file: !1, type: !9)
!54 = !DILocalVariable(name: "T_add.type_index", scope: !42, file: !1, type: !8)
!55 = !DILocalVariable(name: "T_add.handle", scope: !42, file: !1, type: !9)
!56 = !DILocalVariable(name: "add1.a2_shape", scope: !42, file: !1, type: !26)
!57 = !DILocalVariable(name: "add1.a2_strides", scope: !42, file: !1, type: !26)
!58 = !DILocalVariable(name: "dev_id", scope: !42, file: !1, type: !8)
!59 = !DILocalVariable(name: "add1.b2_shape", scope: !42, file: !1, type: !26)
!60 = !DILocalVariable(name: "add1.b2_strides", scope: !42, file: !1, type: !26)
!61 = !DILocalVariable(name: "add1.T_add_shape", scope: !42, file: !1, type: !26)
!62 = !DILocalVariable(name: "add1.T_add_strides", scope: !42, file: !1, type: !26)
!63 = !DILocalVariable(name: "a2", scope: !42, file: !1, type: !35)
!64 = !DILocalVariable(name: "b2", scope: !42, file: !1, type: !35)
!65 = !DILocalVariable(name: "T_add", scope: !42, file: !1, type: !35)
!66 = distinct !DISubprogram(name: "__tvm_ffi_matmul", scope: !1, file: !1, type: !6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !67)
!67 = !{!68, !69, !70, !71}
!68 = !DILocalVariable(name: "self_handle", arg: 1, scope: !66, file: !1, type: !9)
!69 = !DILocalVariable(name: "args", arg: 2, scope: !66, file: !1, type: !9)
!70 = !DILocalVariable(name: "num_args", arg: 3, scope: !66, file: !1, type: !8)
!71 = !DILocalVariable(name: "result", arg: 4, scope: !66, file: !1, type: !9)
!72 = !DILocation(line: 0, scope: !66)
!73 = !DILocalVariable(name: "stack_ffi_any", scope: !66, file: !1, type: !9)
!74 = !DILocalVariable(name: "x.type_index", scope: !66, file: !1, type: !8)
!75 = !DILocalVariable(name: "x.handle", scope: !66, file: !1, type: !9)
!76 = !DILocalVariable(name: "w1.type_index", scope: !66, file: !1, type: !8)
!77 = !DILocalVariable(name: "w1.handle", scope: !66, file: !1, type: !9)
!78 = !DILocalVariable(name: "matmul.type_index", scope: !66, file: !1, type: !8)
!79 = !DILocalVariable(name: "matmul.handle", scope: !66, file: !1, type: !9)
!80 = !DILocalVariable(name: "matmul.x_shape", scope: !66, file: !1, type: !26)
!81 = !DILocalVariable(name: "matmul.x_strides", scope: !66, file: !1, type: !26)
!82 = !DILocalVariable(name: "dev_id", scope: !66, file: !1, type: !8)
!83 = !DILocalVariable(name: "matmul.w1_shape", scope: !66, file: !1, type: !26)
!84 = !DILocalVariable(name: "matmul.w1_strides", scope: !66, file: !1, type: !26)
!85 = !DILocalVariable(name: "matmul.matmul_shape", scope: !66, file: !1, type: !26)
!86 = !DILocalVariable(name: "matmul.matmul_strides", scope: !66, file: !1, type: !26)
!87 = !DILocalVariable(name: "x", scope: !66, file: !1, type: !35)
!88 = !DILocalVariable(name: "w1", scope: !66, file: !1, type: !35)
!89 = !DILocalVariable(name: "matmul", scope: !66, file: !1, type: !35)
!90 = distinct !DISubprogram(name: "__tvm_ffi_matmul1", scope: !1, file: !1, type: !6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !91)
!91 = !{!92, !93, !94, !95}
!92 = !DILocalVariable(name: "self_handle", arg: 1, scope: !90, file: !1, type: !9)
!93 = !DILocalVariable(name: "args", arg: 2, scope: !90, file: !1, type: !9)
!94 = !DILocalVariable(name: "num_args", arg: 3, scope: !90, file: !1, type: !8)
!95 = !DILocalVariable(name: "result", arg: 4, scope: !90, file: !1, type: !9)
!96 = !DILocation(line: 0, scope: !90)
!97 = !DILocalVariable(name: "stack_ffi_any", scope: !90, file: !1, type: !9)
!98 = !DILocalVariable(name: "h.type_index", scope: !90, file: !1, type: !8)
!99 = !DILocalVariable(name: "h.handle", scope: !90, file: !1, type: !9)
!100 = !DILocalVariable(name: "w2.type_index", scope: !90, file: !1, type: !8)
!101 = !DILocalVariable(name: "w2.handle", scope: !90, file: !1, type: !9)
!102 = !DILocalVariable(name: "matmul.type_index", scope: !90, file: !1, type: !8)
!103 = !DILocalVariable(name: "matmul.handle", scope: !90, file: !1, type: !9)
!104 = !DILocalVariable(name: "matmul1.h_shape", scope: !90, file: !1, type: !26)
!105 = !DILocalVariable(name: "matmul1.h_strides", scope: !90, file: !1, type: !26)
!106 = !DILocalVariable(name: "dev_id", scope: !90, file: !1, type: !8)
!107 = !DILocalVariable(name: "matmul1.w2_shape", scope: !90, file: !1, type: !26)
!108 = !DILocalVariable(name: "matmul1.w2_strides", scope: !90, file: !1, type: !26)
!109 = !DILocalVariable(name: "matmul1.matmul_shape", scope: !90, file: !1, type: !26)
!110 = !DILocalVariable(name: "matmul1.matmul_strides", scope: !90, file: !1, type: !26)
!111 = !DILocalVariable(name: "h", scope: !90, file: !1, type: !35)
!112 = !DILocalVariable(name: "w2", scope: !90, file: !1, type: !35)
!113 = !DILocalVariable(name: "matmul", scope: !90, file: !1, type: !35)
!114 = distinct !DISubprogram(name: "__tvm_ffi_relu", scope: !1, file: !1, type: !6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !115)
!115 = !{!116, !117, !118, !119}
!116 = !DILocalVariable(name: "self_handle", arg: 1, scope: !114, file: !1, type: !9)
!117 = !DILocalVariable(name: "args", arg: 2, scope: !114, file: !1, type: !9)
!118 = !DILocalVariable(name: "num_args", arg: 3, scope: !114, file: !1, type: !8)
!119 = !DILocalVariable(name: "result", arg: 4, scope: !114, file: !1, type: !9)
!120 = !DILocation(line: 0, scope: !114)
!121 = !DILocalVariable(name: "stack_ffi_any", scope: !114, file: !1, type: !9)
!122 = !DILocalVariable(name: "z1.type_index", scope: !114, file: !1, type: !8)
!123 = !DILocalVariable(name: "z1.handle", scope: !114, file: !1, type: !9)
!124 = !DILocalVariable(name: "compute.type_index", scope: !114, file: !1, type: !8)
!125 = !DILocalVariable(name: "compute.handle", scope: !114, file: !1, type: !9)
!126 = !DILocalVariable(name: "relu.z1_shape", scope: !114, file: !1, type: !26)
!127 = !DILocalVariable(name: "relu.z1_strides", scope: !114, file: !1, type: !26)
!128 = !DILocalVariable(name: "dev_id", scope: !114, file: !1, type: !8)
!129 = !DILocalVariable(name: "relu.compute_shape", scope: !114, file: !1, type: !26)
!130 = !DILocalVariable(name: "relu.compute_strides", scope: !114, file: !1, type: !26)
!131 = !DILocalVariable(name: "z1", scope: !114, file: !1, type: !35)
!132 = !DILocalVariable(name: "compute", scope: !114, file: !1, type: !35)
!133 = distinct !DISubprogram(name: "add_compute_", scope: !1, file: !1, type: !134, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !136)
!134 = !DISubroutineType(types: !135)
!135 = !{!8, !35, !35, !35, !9}
!136 = !{!137, !138, !139, !140}
!137 = !DILocalVariable(name: "a1", arg: 1, scope: !133, file: !1, type: !35)
!138 = !DILocalVariable(name: "b1", arg: 2, scope: !133, file: !1, type: !35)
!139 = !DILocalVariable(name: "T_add", arg: 3, scope: !133, file: !1, type: !35)
!140 = !DILocalVariable(name: "stack_ffi_any", arg: 4, scope: !133, file: !1, type: !9)
!141 = !DILocation(line: 0, scope: !133)
!142 = !DILocalVariable(name: "a1", scope: !133, file: !1, type: !35)
!143 = !DILocalVariable(name: "b1", scope: !133, file: !1, type: !35)
!144 = !DILocalVariable(name: "T_add", scope: !133, file: !1, type: !35)
!145 = distinct !DISubprogram(name: "add1_compute_", scope: !1, file: !1, type: !134, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !146)
!146 = !{!147, !148, !149, !150}
!147 = !DILocalVariable(name: "a2", arg: 1, scope: !145, file: !1, type: !35)
!148 = !DILocalVariable(name: "b2", arg: 2, scope: !145, file: !1, type: !35)
!149 = !DILocalVariable(name: "T_add", arg: 3, scope: !145, file: !1, type: !35)
!150 = !DILocalVariable(name: "stack_ffi_any", arg: 4, scope: !145, file: !1, type: !9)
!151 = !DILocation(line: 0, scope: !145)
!152 = !DILocalVariable(name: "a2", scope: !145, file: !1, type: !35)
!153 = !DILocalVariable(name: "b2", scope: !145, file: !1, type: !35)
!154 = !DILocalVariable(name: "T_add", scope: !145, file: !1, type: !35)
!155 = distinct !DISubprogram(name: "matmul_compute_", scope: !1, file: !1, type: !134, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !156)
!156 = !{!157, !158, !159, !160}
!157 = !DILocalVariable(name: "x", arg: 1, scope: !155, file: !1, type: !35)
!158 = !DILocalVariable(name: "w1", arg: 2, scope: !155, file: !1, type: !35)
!159 = !DILocalVariable(name: "matmul", arg: 3, scope: !155, file: !1, type: !35)
!160 = !DILocalVariable(name: "stack_ffi_any", arg: 4, scope: !155, file: !1, type: !9)
!161 = !DILocation(line: 0, scope: !155)
!162 = !DILocalVariable(name: "x", scope: !155, file: !1, type: !35)
!163 = !DILocalVariable(name: "w1", scope: !155, file: !1, type: !35)
!164 = !DILocalVariable(name: "matmul", scope: !155, file: !1, type: !35)
!165 = distinct !DISubprogram(name: "matmul1_compute_", scope: !1, file: !1, type: !134, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !166)
!166 = !{!167, !168, !169, !170}
!167 = !DILocalVariable(name: "h", arg: 1, scope: !165, file: !1, type: !35)
!168 = !DILocalVariable(name: "w2", arg: 2, scope: !165, file: !1, type: !35)
!169 = !DILocalVariable(name: "matmul", arg: 3, scope: !165, file: !1, type: !35)
!170 = !DILocalVariable(name: "stack_ffi_any", arg: 4, scope: !165, file: !1, type: !9)
!171 = !DILocation(line: 0, scope: !165)
!172 = !DILocalVariable(name: "h", scope: !165, file: !1, type: !35)
!173 = !DILocalVariable(name: "w2", scope: !165, file: !1, type: !35)
!174 = !DILocalVariable(name: "matmul", scope: !165, file: !1, type: !35)
!175 = distinct !DISubprogram(name: "relu_compute_", scope: !1, file: !1, type: !176, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !178)
!176 = !DISubroutineType(types: !177)
!177 = !{!8, !35, !35, !9}
!178 = !{!179, !180, !181}
!179 = !DILocalVariable(name: "z1", arg: 1, scope: !175, file: !1, type: !35)
!180 = !DILocalVariable(name: "compute", arg: 2, scope: !175, file: !1, type: !35)
!181 = !DILocalVariable(name: "stack_ffi_any", arg: 3, scope: !175, file: !1, type: !9)
!182 = !DILocation(line: 0, scope: !175)
!183 = !DILocalVariable(name: "z1", scope: !175, file: !1, type: !35)
!184 = !DILocalVariable(name: "compute", scope: !175, file: !1, type: !35)
