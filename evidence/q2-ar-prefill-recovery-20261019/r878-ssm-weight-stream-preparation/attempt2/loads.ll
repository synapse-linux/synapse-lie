; ModuleID = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration/tools/qualification/ssm-weight-stream-compiler-probe.cpp'
source_filename = "/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration/tools/qualification/ssm-weight-stream-compiler-probe.cpp"
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

%struct.uint4 = type { i32, i32, i32, i32 }

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: read)
define hidden range(i32 0, 65536) i32 @ssm_stream_scale_native(ptr addrspace(8) nofree readonly captures(none) %0, i32 noundef %1) local_unnamed_addr #0 {
  %3 = tail call noundef i16 @llvm.amdgcn.raw.ptr.buffer.load.i16(ptr addrspace(8) %0, i32 %1, i32 0, i32 0)
  %4 = zext i16 %3 to i32
  ret i32 %4
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: read)
define hidden range(i32 0, 65536) i32 @ssm_stream_scale_candidate(ptr addrspace(8) nofree readonly captures(none) %0, i32 noundef %1) local_unnamed_addr #0 {
  %3 = tail call noundef i16 @llvm.amdgcn.raw.ptr.buffer.load.i16(ptr addrspace(8) %0, i32 %1, i32 0, i32 2)
  %4 = zext i16 %3 to i32
  ret i32 %4
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: read)
define hidden %struct.uint4 @ssm_stream_codes_native(ptr addrspace(8) nofree readonly captures(none) %0, i32 noundef %1) local_unnamed_addr #0 {
  %3 = tail call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %0, i32 %1, i32 0, i32 0)
  %4 = extractelement <4 x i32> %3, i64 0
  %5 = insertvalue %struct.uint4 poison, i32 %4, 0
  %6 = extractelement <4 x i32> %3, i64 1
  %7 = insertvalue %struct.uint4 %5, i32 %6, 1
  %8 = extractelement <4 x i32> %3, i64 2
  %9 = insertvalue %struct.uint4 %7, i32 %8, 2
  %10 = extractelement <4 x i32> %3, i64 3
  %11 = insertvalue %struct.uint4 %9, i32 %10, 3
  ret %struct.uint4 %11
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: read)
define hidden %struct.uint4 @ssm_stream_codes_candidate(ptr addrspace(8) nofree readonly captures(none) %0, i32 noundef %1) local_unnamed_addr #0 {
  %3 = tail call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %0, i32 %1, i32 0, i32 2)
  %4 = extractelement <4 x i32> %3, i64 0
  %5 = insertvalue %struct.uint4 poison, i32 %4, 0
  %6 = extractelement <4 x i32> %3, i64 1
  %7 = insertvalue %struct.uint4 %5, i32 %6, 1
  %8 = extractelement <4 x i32> %3, i64 2
  %9 = insertvalue %struct.uint4 %7, i32 %8, 2
  %10 = extractelement <4 x i32> %3, i64 3
  %11 = insertvalue %struct.uint4 %9, i32 %10, 3
  ret %struct.uint4 %11
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: read)
declare i16 @llvm.amdgcn.raw.ptr.buffer.load.i16(ptr addrspace(8) readonly captures(none), i32, i32, i32 immarg) #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: read)
declare <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) readonly captures(none), i32, i32, i32 immarg) #1

attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: read) "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "amdgpu-no-wwm" "no-builtins" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx1151" "target-features"="-cumode" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: read) }

!llvm.module.flags = !{!0, !1}
!llvm.ident = !{!2}
!llvm.errno.tbaa = !{!3}

!0 = !{i32 1, !"amdhsa_code_object_version", i32 600}
!1 = !{i32 8, !"PIC Level", i32 2}
!2 = !{!"clang version 23.1.4"}
!3 = !{!4, !5, i64 0}
!4 = !{!"__libc_errno", !5, i64 0}
!5 = !{!"int", !6, i64 0}
!6 = !{!"omnipotent char", !7, i64 0}
!7 = !{!"Simple C++ TBAA"}
