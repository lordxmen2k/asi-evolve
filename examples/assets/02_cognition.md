# String reversal tips

1. **Python slicing is the cleanest approach.** `s[::-1]` returns a
   new string with the characters reversed. It is O(n) and works on
   any string input.

2. **Don't use `reversed()` + join.** Slower than slicing because it
   allocates a generator + list + concatenation.

3. **The empty string must return an empty string.** Slicing already
   handles this correctly.

4. **Single-character strings must return themselves.** `"a"[::-1]` is
   `"a"`. Do not accidentally loop and return `""`.
