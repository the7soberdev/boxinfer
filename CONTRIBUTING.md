# Contributing to BoxInfer (`boxinfer`)

Thank you for helping improve BoxInfer!

## Ground Rules

1. **Zero secrets or personal environment data:** Never commit `.pfx`, `.cer`, `.key`, `.env`, Device Portal credentials, Live Device IDs, or personal LAN IPs/paths. Use environment variables (`XBOX_HOST`, `XBOX_PORT`, `XMOE_TEST_PATH`, `MLX_MODEL`) or placeholders like `<XBOX_IP>`.
2. **Preserve UWP package identity:** Do not alter `<Identity>` in `src/Package.appxmanifest` without coordinating, as in-place Dev Mode updates rely on package identity continuity to preserve `LocalState\Models\`.
3. **Verify parity & tests locally before opening a PR:**

```bash
make -C tests/lmhead lmhead
make -C tests/engine
make -C tests/model
bash tests/server/run_all.sh
python3 -m unittest tests/test_mlx_server.py tests/test_xmoe_pack.py -v
```

## Architecture Notes

- **Xbox Series X D3D12 (`src/`):** Keep `D3D12_HEAP_TYPE_DEFAULT` GPU allocation ceilings within the UWP `4.94 GiB` app memory cap (`kDxgiLocalCeilingBytes = 3.90 GiB`), maintain single-fence token decode, and verify logits cosine similarity against `tools/parity/`.
- **Apple Silicon MLX (`backends/mlx/`):** Keep `GET /health`, `GET /v1/models`, `POST /v1/models/{load,unload}`, and `POST /v1/chat/completions` schema-identical with the D3D12 HTTP bridge.
