# VANTA-RD v0.1 (experimental)

Compositional extension of VANTA-RN. Depth one exactly reproduces RN's
scalar prediction. Intermediate blocks return F contextual scalar features;
each following block computes new feature-specific affine Q/K projections
and applies RN normalization and residual aggregation. Independent parameters
per block; fixed elementwise identity or Swish between blocks; one final
affine readout. For depth L, aggregation arithmetic is O(LFd) at fixed
width and constant per-feature map cost. See experiments/ex07/README.md.
