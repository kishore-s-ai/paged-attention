How PagedAttention speeds up inference
Autoregressive generation (one token at a time) needs the model to remember every token it has already produced. It keeps each token's Key and Value vectors in GPU memory, and this memory is called the KV cache. For long contexts and many users, the KV cache — not the model weights — is usually what limits how many requests can run at once.
A normal setup reserves one big, continuous chunk of GPU memory for each request, sized for the maximum possible output length. That causes three problems:
1. Internal waste — a request that stops after 50 tokens still holds memory reserved for 2048.
2. External fragmentation — differently sized reservations leave unusable gaps between them.
3. No sharing — two requests with the same system prompt or chat history each store a full copy of those tokens.
PagedAttention fixes this by borrowing the idea of virtual memory and paging from operating systems:
- The KV cache is split into fixed-size blocks (pages), each holding a small number of tokens (for example 16).
- Blocks do not have to be next to each other in GPU memory — they can be scattered anywhere.
- Each request has a block table that maps its logical token positions to physical blocks, just like a page table maps virtual addresses to RAM frames.
Request A block table:
  token block 0  ->  physical block 7
  token block 1  ->  physical block 2
  token block 2  ->  physical block 19  (shared with Request B)

Request B block table:
  token block 0  ->  physical block 7   (same shared prefix)
  token block 1  ->  physical block 11
During the attention step, the GPU kernel reads the K/V data by following the block table, so it works correctly even though the blocks are non-contiguous.
Blocks are allocated on demand as new tokens are generated, so a request only uses memory for the tokens it actually produces. Finished requests release their blocks back to a shared pool, and requests with a common prefix can point at the same physical blocks (with copy-on-write if one of them starts to diverge).
The result is almost no wasted KV-cache memory and much less fragmentation. More requests fit in the same VRAM, which is why in the numbers above vLLM handles 100 requests in 1.06 s while normal transformers handles 10 in 36.5 s. PagedAttention provides the memory headroom; continuous batching then keeps that memory filled with work so the GPU never sits idle.
