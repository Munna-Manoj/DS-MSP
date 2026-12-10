---
description: Understand DS-MSP's optional heap-release helper for long-running processes and its platform-dependent return value.
---

# Runtime memory helper

`ds_msp.heap.release_free_heap()` requests release of free heap pages where the platform provides the supported allocator operation. It is a runtime utility for long-running workflows, not a camera-calibration setting.

Check the function's return value rather than assuming it releases memory on every operating system. The helper does not change the lifetime of live Python objects or replace normal array ownership and cleanup.

::: ds_msp.heap
