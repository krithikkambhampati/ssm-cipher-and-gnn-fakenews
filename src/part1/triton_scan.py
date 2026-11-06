import torch
import triton
import triton.language as tl

BLOCK_D = 32


@triton.jit
def _scan_forward(u_ptr, dt_ptr, a_ptr, b_ptr, c_ptr, skip_ptr, y_ptr, h_ptr, length, d_inner, N: tl.constexpr, BLOCK_D: tl.constexpr, SAVE_STATES: tl.constexpr):
    batch = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    n = tl.arange(0, N)
    d_mask = d < d_inner
    a = tl.load(a_ptr + d[:, None] * N + n[None, :], mask=d_mask[:, None], other=0.0)
    skip = tl.load(skip_ptr + d, mask=d_mask, other=0.0)
    h = tl.zeros((BLOCK_D, N), dtype=tl.float32)
    for t in range(length):
        row = batch * length + t
        u = tl.load(u_ptr + row * d_inner + d, mask=d_mask, other=0.0)
        dt = tl.load(dt_ptr + row * d_inner + d, mask=d_mask, other=0.0)
        b = tl.load(b_ptr + row * N + n)
        c = tl.load(c_ptr + row * N + n)
        h = tl.exp(dt[:, None] * a) * h + (dt * u)[:, None] * b[None, :]
        y = tl.sum(h * c[None, :], axis=1) + u * skip
        tl.store(y_ptr + row * d_inner + d, y, mask=d_mask)
        if SAVE_STATES:
            tl.store(h_ptr + (row * d_inner + d[:, None]) * N + n[None, :], h, mask=d_mask[:, None])


@triton.jit
def _scan_backward(u_ptr, dt_ptr, a_ptr, b_ptr, c_ptr, skip_ptr, h_ptr, dy_ptr, du_ptr, ddt_ptr, da_ptr, db_ptr, dc_ptr, dskip_ptr, length, d_inner, d_blocks, N: tl.constexpr, BLOCK_D: tl.constexpr):
    batch = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    d = block * BLOCK_D + tl.arange(0, BLOCK_D)
    n = tl.arange(0, N)
    d_mask = d < d_inner
    a = tl.load(a_ptr + d[:, None] * N + n[None, :], mask=d_mask[:, None], other=0.0)
    skip = tl.load(skip_ptr + d, mask=d_mask, other=0.0)
    grad_h = tl.zeros((BLOCK_D, N), dtype=tl.float32)
    decay_next = tl.zeros((BLOCK_D, N), dtype=tl.float32)
    grad_a = tl.zeros((BLOCK_D, N), dtype=tl.float32)
    grad_skip = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for i in range(length):
        t = length - 1 - i
        row = batch * length + t
        u = tl.load(u_ptr + row * d_inner + d, mask=d_mask, other=0.0)
        dt = tl.load(dt_ptr + row * d_inner + d, mask=d_mask, other=0.0)
        dy = tl.load(dy_ptr + row * d_inner + d, mask=d_mask, other=0.0)
        b = tl.load(b_ptr + row * N + n)
        c = tl.load(c_ptr + row * N + n)
        h = tl.load(h_ptr + (row * d_inner + d[:, None]) * N + n[None, :], mask=d_mask[:, None], other=0.0)
        h_prev = tl.load(h_ptr + ((row - 1) * d_inner + d[:, None]) * N + n[None, :], mask=d_mask[:, None] & (t > 0), other=0.0)
        decay = tl.exp(dt[:, None] * a)
        grad_h = grad_h * decay_next + dy[:, None] * c[None, :]
        grad_decay = grad_h * h_prev * decay
        grad_drive = tl.sum(grad_h * b[None, :], axis=1)
        tl.store(ddt_ptr + row * d_inner + d, tl.sum(grad_decay * a, axis=1) + grad_drive * u, mask=d_mask)
        tl.store(du_ptr + row * d_inner + d, grad_drive * dt + dy * skip, mask=d_mask)
        part = (batch * d_blocks + block) * length + t
        tl.store(db_ptr + part * N + n, tl.sum(grad_h * (dt * u)[:, None], axis=0))
        tl.store(dc_ptr + part * N + n, tl.sum(h * dy[:, None], axis=0))
        grad_a += grad_decay * dt[:, None]
        grad_skip += u * dy
        decay_next = decay
    tl.store(da_ptr + (batch * d_inner + d[:, None]) * N + n[None, :], grad_a, mask=d_mask[:, None])
    tl.store(dskip_ptr + batch * d_inner + d, grad_skip, mask=d_mask)


class SelectiveScanTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, delta, A, B, C, D):
        u, delta, A, B, C, D = (t.float().contiguous() for t in (u, delta, A, B, C, D))
        batch, length, d_inner = u.shape
        d_state = A.shape[1]
        assert d_state & (d_state - 1) == 0
        save = any(ctx.needs_input_grad)
        y = torch.empty_like(u)
        h = torch.empty(batch, length, d_inner, d_state, device=u.device, dtype=torch.float32) if save else y
        grid = (batch, triton.cdiv(d_inner, BLOCK_D))
        _scan_forward[grid](u, delta, A, B, C, D, y, h, length, d_inner, N=d_state, BLOCK_D=BLOCK_D, SAVE_STATES=save)
        if save:
            ctx.save_for_backward(u, delta, A, B, C, D, h)
        return y

    @staticmethod
    def backward(ctx, dy):
        u, delta, A, B, C, D, h = ctx.saved_tensors
        batch, length, d_inner = u.shape
        d_state = A.shape[1]
        d_blocks = triton.cdiv(d_inner, BLOCK_D)
        dy = dy.float().contiguous()
        du, ddelta = torch.empty_like(u), torch.empty_like(delta)
        dA = torch.empty(batch, d_inner, d_state, device=u.device, dtype=torch.float32)
        dB = torch.empty(batch, d_blocks, length, d_state, device=u.device, dtype=torch.float32)
        dC = torch.empty_like(dB)
        dD = torch.empty(batch, d_inner, device=u.device, dtype=torch.float32)
        _scan_backward[(batch, d_blocks)](u, delta, A, B, C, D, h, dy, du, ddelta, dA, dB, dC, dD, length, d_inner, d_blocks, N=d_state, BLOCK_D=BLOCK_D)
        return du, ddelta, dA.sum(0), dB.sum(1), dC.sum(1), dD.sum(0)


def selective_scan_triton(u, delta, A, B, C, D):
    return SelectiveScanTriton.apply(u, delta, A, B, C, D)
