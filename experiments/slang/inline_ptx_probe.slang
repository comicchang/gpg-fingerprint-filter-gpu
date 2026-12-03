// Slang target-intrinsic probe: inline PTX LOP3 + funnel shift for CUDA.
//
// Compile:
//   slangc inline_ptx_probe.slang -target cuda -entry main -stage compute -o inline_ptx_probe.cu
//
// Observed in the generated CUDA source:
//   asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(r) : ...)
//   __funnelshift_l((_S3), (_S3), (5U))
// i.e. the hand-written CUDA hot-path intrinsics survive through Slang's CUDA target.

RWStructuredBuffer<uint> gOut;

uint lop3Ch(uint b, uint c, uint d)
{
    __target_switch
    {
    case cuda:
        __requirePrelude(R"(
__device__ __forceinline__ unsigned int lop3_ch_impl(unsigned int b, unsigned int c, unsigned int d) {
    unsigned int r;
    asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(r) : "r"(b), "r"(c), "r"(d));
    return r;
}
)");
        __intrinsic_asm "lop3_ch_impl($0, $1, $2)";
    default:
        return d ^ (b & (c ^ d));
    }
}

uint rotl(uint x, uint n)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__funnelshift_l($0, $0, $1)";
    default:
        return (x << n) | (x >> (32 - n));
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint x = tid.x * 0x9e3779b9u;
    gOut[tid.x] = rotl(lop3Ch(x, x + 1, x + 2), 5);
}