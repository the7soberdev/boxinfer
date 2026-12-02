#!/usr/bin/env python3
"""Unit tests for streaming tools/pack_xmoe.py (.xmoe v1 round-trip & RSS)."""
import argparse
import os
import resource
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))

import pack_xmoe  # noqa: E402
import repack_moe  # noqa: E402


class TestPackXmoe(unittest.TestCase):
    def test_streaming_roundtrip_and_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            src_gguf = os.path.join(d, "synth_moe.gguf")
            out_xmoe = os.path.join(d, "synth_moe.xmoe")
            hashes_json = os.path.join(d, "samples.json")

            repack_moe.make_synthetic(src_gguf, layers=2, experts=4, hidden=1024, inter=512, vocab=128)

            rc = pack_xmoe.cmd_pack(argparse.Namespace(
                source=src_gguf,
                source_url=None,
                output=out_xmoe,
                types_manifest=None,
                source_sha256="",
                allow_unverified=False,
            ))
            self.assertEqual(rc, 0)

            rc_v = pack_xmoe.cmd_verify(argparse.Namespace(
                xmoe=out_xmoe,
                source=src_gguf,
                sample_hashes=None,
                samples=0,
                seed=42,
                all=True,
            ))
            self.assertEqual(rc_v, 0)

            rc_h = pack_xmoe.cmd_sample_hashes(argparse.Namespace(
                source=src_gguf,
                output=hashes_json,
                samples=0,
                seed=42,
                all=True,
            ))
            self.assertEqual(rc_h, 0)

            os.remove(src_gguf)
            rc_v2 = pack_xmoe.cmd_verify(argparse.Namespace(
                xmoe=out_xmoe,
                source=None,
                sample_hashes=hashes_json,
                samples=0,
                seed=42,
                all=True,
            ))
            self.assertEqual(rc_v2, 0)

            meta = pack_xmoe.read_xmoe_meta(out_xmoe)
            self.assertEqual(meta["layers"], 2)
            self.assertEqual(meta["experts"], 4)
            self.assertEqual(meta["stride"], 24)
            self.assertEqual(meta["table_n"], 8)
            for off, g, u, dn, flags in meta["table"]:
                self.assertEqual(off % pack_xmoe.PAGE, 0)
                self.assertGreater(g + u + dn, 0)
                self.assertEqual(flags, 1)

            rss_bytes = None
            if os.path.isfile("/proc/self/status"):
                with open("/proc/self/status", encoding="utf-8") as sf:
                    for line in sf:
                        if line.startswith("VmHWM:"):
                            rss_bytes = int(line.split()[1]) * 1024
                            break
            if rss_bytes is None:
                rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            self.assertLess(rss_bytes, 256 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
