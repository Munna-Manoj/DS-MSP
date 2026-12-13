---
description: Understand DS-MSP's optional heap-release helper for long-running processes and its platform-dependent return value.
---

# Runtime memory helper

After processing a batch of images, the memory allocator may keep unused pages for reuse. The heap helper asks the allocator to return those pages to the operating system.

<details class="field-guide" markdown="1">
<summary>How much memory is still live?</summary>

Change the number and representation of frames held by the application. Compare live array bytes with process memory before interpreting an allocator’s return value.

<div data-field="memory"></div>

</details>

Release references to large arrays first. A true result means the allocator returned memory. A false result can mean there was nothing to release, the call failed or the platform lacks the glibc function. Live arrays remain allocated.

::: ds_msp.heap
