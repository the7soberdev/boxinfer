ByteAddressBuffer W : register(t0);
RWByteAddressBuffer Out : register(u0);

// 4096 waves, 5280 bytes per wave = 21.63 MB total. Pure coalesced uint4 reads.
[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint row = tid.x / 64u;
    uint lane = tid.x % 64u;
    uint sum = 0;
    uint base = row * 5280u;
    [loop] for (uint i = lane * 4u; i < 1320u; i += 256u)
    {
        uint4 v = W.Load4(base + i * 4u);
        sum += v.x + v.y + v.z + v.w;
    }
    Out.Store(row * 4u, sum);
}
