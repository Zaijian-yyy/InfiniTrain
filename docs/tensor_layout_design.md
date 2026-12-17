# Tensor layout and CPU training spine

Base: `9df8a0ce764ca5976d24911c77b763a3a8004c87`.

## Scope and decisions

This first implementation targets the CPU FP32 training path:
`parameter -> transpose view -> add / contiguous -> backward -> SGD`.
It is not the complete competition submission. CUDA transpose retains its
existing materializing implementation until stride kernels are available.

| Decision | Initial implementation |
| --- | --- |
| Storage | Reuse shared `TensorBuffer`; views keep the allocation alive. |
| Sizes and strides | Tensor owns independent metadata; strides count elements. |
| Offset | Preserve the legacy byte-offset constructor and `SetData` contract; expose `StorageOffset()` in elements. |
| Data pointer | Already includes storage offset; kernel indexing adds strides only. |
| View scope | CPU transpose and same-shape aliases; reshape through `View` initially requires contiguous input unless the shape is unchanged. |
| Materialization | CPU `CopyFrom` traverses logical indices; `Contiguous` is differentiable and returns itself when already contiguous. |
| Operator boundary | Functions without native stride support materialize inputs before forward; backward contributions are made contiguous before legacy accumulation. |
| Add | CPU binary forward consumes both inputs' real strides, retaining the existing one-way broadcasting contract. |
| Gradients | Follow graph edges, independent of data aliases. No shared gradient storage is inferred from shared parameter storage. |
| Mutation | General autograd-aware in-place/version tracking is deferred; do not mutate saved activations between forward and backward. |

For a logical index `i`, the element address is
`storage_base + (storage_offset + sum(i[d] * stride[d])) * element_size`.
`SizeInBytes()` continues to describe logical values, not backing allocation
capacity or the address span of a view.

## Acceptance

Tests must verify transpose aliases, offset preservation, detached layout,
storage lifetime, materialization order, non-contiguous copy destinations,
invalid view boundaries, two independent parameter gradients, branched gradient
accumulation, and multiple SGD updates with independently calculated expected
values. CPU tests belong in the existing CTest/GTest suites.

## Deferred competition requirements

Slice/Narrow/Permute/Expand/Chunk/Split views; general compatible non-contiguous
View inference; CUDA/other accelerator stride kernels; GEMM and normalization
adaptation; a structured Feedback aggregation API; storage version checks and
general in-place semantics; whole-model and designated-backend performance
validation. Existing fallback copies are correctness scaffolding and must be
measured before making performance claims.
