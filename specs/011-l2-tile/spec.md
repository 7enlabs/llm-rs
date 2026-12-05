# 011: tile the weights to fit L2, and stream sixteen activations through the tile

Spec 005 tried to close the gap to llama.cpp by keeping four weight rows in flight and found the
premise did not hold: four activations per pass already reached 37,5 GB/s on a box whose single thread
streaming ceiling is 31 to 35 GB/s, and end to end it bought 3%. The arithmetic that follows is that
llama.cpp's 162 ms on a 129 token prompt cannot be moving 400 MB of weights twelve point nine times;
it must hold a weight tile in L2 and stream many more tokens through that tile before it moves on.

This spec is that design, and it starts with a measurement rather than a kernel, because the last one
started with a premise and the premise was wrong.

**FR-001.** A bench reports GB/s for a 37,7 MB matrix streamed with 4, 8, 16 and 32 activations per
weight load, with the tile sized to the machine's L2, on the work box, three runs a point, median and
range.

**FR-002.** The bench prints how many weight bytes each activation costs, so the reader can see the
traffic fall as activations per tile rise, instead of inferring it.

**FR-003.** If the 16 or 32 activation configuration beats the current four activation path by more
than 15% on the bench, the engine grows a tile path chosen automatically for the matrices that fit the
tile, with the row path kept as the fallback.

**FR-004.** Whatever the bench says, the gate prints the prompt pass time and the multiple against
llama.cpp's 162 ms, so a rejected design leaves a number behind rather than a paragraph.

**FR-005.** If the bench rejects the design, this spec is closed with the numbers and no kernel is
written; a rejected design is a result, not a debt.
