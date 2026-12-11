# ADR-0047: Explicit camera models and guarded OpenCV calibration handoff

- **Status:** Accepted
- **Date:** 2026-12-11
- **Requirements:** FR-INTEROP-001, FR-INTEROP-006
- **Component:** ARC-INTEROP

## Context

The original `ds_msp.cv` functions interpret positional `K, D` as Double Sphere
parameters. OpenCV's fisheye and perspective families assign different meanings
to distortion arrays, including arrays of the same length. A function name or
coefficient count cannot identify the intended camera geometry.

Applications also need to carry observations, poses and image maps between the
libraries without refitting a lens at every step. Native fisheye calibration can
benefit from an estimated intrinsic seed, but its public interface does not
accept external initial board poses.

## Decision

Keep the existing function names and legacy positional Double Sphere behavior.
Add keyword-only `model=` arguments accepting the structural `CameraModel`
protocol. Use explicit helpers for array normalization and validation. No
decorator changes global OpenCV behavior or chooses a distortion family.

Import native intrinsics with an explicit `family`. Export only exactly
representable built-in KB and RadTan models, returning a typed, tuple-compatible
parameter record. Other models use model-aware operations or an explicitly
requested and evaluated approximation. Image arrays retain their channel order;
object-to-camera Rodrigues poses retain their units and frame convention.

Offer `calibrateFisheye` as an opt-in high-level operation. It estimates KB
intrinsics through the shared calibration service, requires a converged and
complete result, validates the native projection/inverse domain, and supplies
only the resulting intrinsic guess to native OpenCV. Native condition checking
and extrinsic recomputation remain enabled. Validate all returned poses and
points against the KB model. Failures identify their stage; no hidden fallback
disables validation. This is an intrinsic handoff, not a native pose replacement.

Represent calibration output and seed diagnostics with dataclasses. The output
owns read-only arrays and offers `as_opencv()` to obtain mutable copies in the
usual five-value calibration layout. Result validity does not certify optical
accuracy; applications must assess residuals, coverage and independent data.

The interoperability layer may depend on `ops` and `calib` services. Update
ARC-INTEROP accordingly. Lower layers do not import the interoperability facade;
core, data, geometry and model math retain their existing dependency boundaries.

## Alternatives and consequences

A decorator or global `cv2` patch would obscure which solver and camera family
a call uses. Dispatch by distortion length is ambiguous. A bound camera wrapper
would duplicate the current function surface without removing that ambiguity.
The explicit protocol and typed results fit existing Python callers and remain
inspectable by type checkers and IDEs.

Native KB/RadTan parameters share formulas with DS-MSP only over the supported
native domain. A full-sphere model-aware projection does not expand native
OpenCV's domain. Unsupported output buffers, skew, pose guesses and map options
must have explicit behavior rather than implied API parity.

CI exercises the compatibility surface on OpenCV 4.13 and 5.0. The handoff
already performs substantial DS-MSP fitting before the native solve; it is not
a claim of a cheaper initializer. Regression tests and documentation examples
generate their own synthetic observations.
