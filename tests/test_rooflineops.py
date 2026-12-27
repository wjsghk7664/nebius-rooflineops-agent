"""Unit, Xid/XML/NCCL forensics, multi-turn Nemotron tool-loop, VL vision, MCP & HTTP E2E tests."""

import base64
import json
import struct
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rooflineops.agent import run_autonomous_triage, run_visual_diagnostics, verify_replacement_recovery
from rooflineops.gpu_gate import run_hardware_audit
from rooflineops.mcp_server import handle_rpc_request
from rooflineops.nebius_client import verify_numeric_grounding
from rooflineops.roofline import compare_nebius_nvidia_fleet, simulate_batch_sweep, simulate_roofline
from rooflineops.server import make_handler
from rooflineops.xid_parser import (
    SAMPLE_DMESG_XID_LOG,
    SAMPLE_NCCL_LOG,
    SAMPLE_NVIDIA_SMI_XML,
    parse_dmesg_xid_log,
    parse_nccl_busbw_log,
    parse_nvidia_smi_xml,
)


def _tiny_png_data_url(width: int = 320, height: int = 180) -> str:
    # Minimal valid PNG signature + IHDR chunk sufficient for header inspection & base64 validation
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


class TestRooflineOps(unittest.TestCase):
    def test_healthy_hgx_h200_clears_gate_for_nemotron_3_super_120b(self) -> None:
        res = run_autonomous_triage(
            scenario="healthy_hgx_h200_nebius",
            gpu_id="h200_sxm",
            num_gpus=8,
            model_id="nemotron_3_super_120b",
            weight_bpw=4.5,
            kv_precision="fp8",
            context_len=32768,
            batch_size=4,
        )
        self.assertEqual(res["overall_verdict"], "PASS_DEPLOY")
        self.assertEqual(len(res["hardware_audit"]["gpus"]), 8)
        self.assertEqual(res["hardware_audit"]["stragglers"], [])
        self.assertGreater(res["roofline_simulation"]["performance"]["ridge_point_flop_b"], 100.0)

    def test_silent_straggler_gpu5_caught_by_zscore(self) -> None:
        hw = run_hardware_audit(scenario="straggler_thermal_gpu5")
        self.assertEqual(hw["verdict"], "FAIL_DISQUALIFY")
        self.assertEqual(len(hw["stragglers"]), 1)
        self.assertEqual(hw["stragglers"][0]["index"], 5)
        self.assertGreater(hw["stragglers"][0]["zscore"], 2.0)
        self.assertIn("scontrol update NodeName=nebius-h200-hgx-04 State=DRAIN", hw["runbook"]["slurm"])

    def test_xid79_and_dmesg_decoder_classifies_fatal_rma(self) -> None:
        parsed = parse_dmesg_xid_log(SAMPLE_DMESG_XID_LOG, node_name="nebius-h200-hgx-07")
        self.assertEqual(parsed["worst_severity"], "FATAL_RMA")
        codes = [e["xid"] for e in parsed["events"]]
        self.assertIn(79, codes)
        self.assertIn(74, codes)
        self.assertIn(63, codes)
        self.assertIn("kubectl taint nodes nebius-h200-hgx-07", parsed["runbook"]["kubernetes"])

    def test_nvidia_smi_xml_parser_catches_ecc_pcie_and_tdp_cap(self) -> None:
        xml_res = parse_nvidia_smi_xml(SAMPLE_NVIDIA_SMI_XML, node_name="nebius-h200-hgx-04")
        self.assertEqual(xml_res["verdict"], "FAIL_DISQUALIFY")
        self.assertEqual(xml_res["worst_severity"], "FATAL_RMA")
        self.assertEqual(xml_res["gpu_count"], 2)
        self.assertEqual(len(xml_res["gpus"][0]["flags"]), 0)
        self.assertGreaterEqual(len(xml_res["gpus"][1]["flags"]), 4)

    def test_cgroup_oom_trap_and_vram_remediation(self) -> None:
        hw = run_hardware_audit(scenario="cgroup_oom_trap")
        self.assertEqual(hw["verdict"], "FAIL_DISQUALIFY")
        oom = simulate_roofline(
            gpu_id="rtx_3090",
            num_gpus=1,
            model_id="qwen3_14b",
            weight_bpw=8.0,
            kv_precision="fp16",
            context_len=65536,
            batch_size=1,
            os_mode="windows_desktop",
        )
        self.assertEqual(oom["verdict"], "FAIL_OOM")
        fixed = simulate_roofline(
            gpu_id="rtx_3090",
            num_gpus=1,
            model_id="qwen3_14b",
            weight_bpw=8.0,
            kv_precision="int8",
            context_len=65536,
            batch_size=1,
            os_mode="headless_linux",
        )
        self.assertEqual(fixed["verdict"], "PASS")

    def test_mcp_jsonrpc_7_tools_including_vl(self) -> None:
        listed = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        names = [t["name"] for t in listed["result"]["tools"]]
        self.assertEqual(len(names), 7)
        self.assertIn("parse_xid_dmesg", names)
        self.assertIn("parse_nvidia_smi_xml", names)
        self.assertIn("parse_nccl_busbw", names)
        self.assertIn("analyze_dashboard_screenshot", names)

        called = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "parse_xid_dmesg", "arguments": {"log_text": SAMPLE_DMESG_XID_LOG}},
            }
        )
        payload = json.loads(called["result"]["content"][0]["text"])
        self.assertEqual(payload["worst_severity"], "FATAL_RMA")

        vl_called = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "analyze_dashboard_screenshot",
                    "arguments": {"image_data_url": _tiny_png_data_url(), "context_note": "GPU5 thermal 84C straggler"},
                },
            }
        )
        vl_payload = json.loads(vl_called["result"]["content"][0]["text"])
        self.assertEqual(vl_payload["image_meta"]["width"], 320)
        self.assertEqual(vl_payload["recommended_scenario"], "straggler_thermal_gpu5")

    def test_multi_turn_nemotron_tool_loop_and_hallucination_critic(self) -> None:
        ok_good, _ = verify_numeric_grounding("Expected decode is 2500 tok/s.", [2520.0])
        self.assertTrue(ok_good)
        ok_bad, errs = verify_numeric_grounding("Expected decode is 99999 tok/s.", [2520.0])
        self.assertFalse(ok_bad)
        self.assertEqual(len(errs), 1)

        turn_counter = {"n": 0}
        seen_tool_roles = []

        class MockNebiusHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                turn_counter["n"] += 1
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
                msgs = req.get("messages", [])
                for m in msgs:
                    if m.get("role") == "tool":
                        seen_tool_roles.append(m.get("name"))

                if turn_counter["n"] == 1:
                    # Turn 1: Nemotron requests two tool calls autonomously
                    resp = {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "compare_nebius_nvidia_fleet",
                                                "arguments": json.dumps({"model_id": "nemotron_3_super_120b"}),
                                            },
                                        },
                                        {
                                            "id": "call_2",
                                            "type": "function",
                                            "function": {
                                                "name": "generate_quarantine_runbook",
                                                "arguments": json.dumps(
                                                    {"node_name": "nebius-h200-hgx-04", "reason": "gpu5_straggler"}
                                                ),
                                            },
                                        },
                                    ],
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250},
                    }
                elif turn_counter["n"] == 2:
                    # Turn 2: Deliberately hallucinate 99999 tok/s to trigger Physics Critic rejection
                    resp = {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "Drain GPU5. Cluster achieves 99999 tok/s.",
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 400, "completion_tokens": 30, "total_tokens": 430},
                    }
                else:
                    # Turn 3: Corrected grounded synthesis after critic rejection
                    resp = {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "Drain nebius-h200-hgx-04 immediately due to GPU5 thermal straggler.",
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 500, "completion_tokens": 30, "total_tokens": 530},
                    }

                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockNebiusHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            res = run_autonomous_triage(
                scenario="straggler_thermal_gpu5",
                gpu_id="h200_sxm",
                num_gpus=8,
                model_id="nemotron_3_super_120b",
                nebius_api_key="test-nebius-key",
                nebius_base_url=f"http://127.0.0.1:{port}/v1",
            )
            inf = res["nebius_inference"]
            self.assertEqual(inf["mode"], "nebius_token_factory_live")
            self.assertEqual(inf["turns_used"], 3)
            self.assertEqual(len(inf["tool_invocations"]), 2)
            self.assertEqual(inf["critic_status"], "GROUNDED_AFTER_CORRECTION")
            self.assertIn("compare_nebius_nvidia_fleet", seen_tool_roles)
            self.assertIn("generate_quarantine_runbook", seen_tool_roles)
            self.assertIn("Drain nebius-h200-hgx-04", res["sre_report_markdown"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_vision_diagnostics_mock_nemotron_vl(self) -> None:
        captured = {}

        class MockVlHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
                captured["model"] = req["model"]
                captured["part_type"] = req["messages"][0]["content"][1]["type"]
                resp = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "severity": "CORDON_REBOOT",
                                        "recommended_scenario": "straggler_thermal_gpu5",
                                        "anomalies": ["GPU5 reaches 84C while peers hold 55C"],
                                        "summary": "GPU5 thermal throttle detected on Grafana DCGM panel.",
                                    }
                                ),
                            }
                        }
                    ]
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockVlHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            out = run_visual_diagnostics(
                image_data_url=_tiny_png_data_url(520, 176),
                context_note="DCGM panel",
                node_name="nebius-h200-hgx-04",
                nebius_api_key="test-key",
                nebius_base_url=f"http://127.0.0.1:{port}/v1",
            )
            self.assertEqual(captured["model"], "nvidia/nemotron-3.5-super-vl-120b-a12b")
            self.assertEqual(captured["part_type"], "image_url")
            self.assertEqual(out["mode"], "nebius_vl_live")
            self.assertEqual(out["severity"], "CORDON_REBOOT")
            self.assertEqual(out["image_meta"]["width"], 520)
            self.assertIn("scontrol update NodeName=nebius-h200-hgx-04", out["runbook"]["slurm"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_http_workbench_end_to_end(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            health = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health").read())
            self.assertEqual(health["status"], "ok")

            cat = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/catalog").read())
            self.assertIn("api.tokenfactory.nebius.com", cat["nebius"]["base_url"])

            t_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/triage",
                data=json.dumps({"scenario": "xid79_nvlink_hgx_fault", "gpu_id": "h200_sxm", "num_gpus": 8}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t_out = json.loads(urllib.request.urlopen(t_req).read())
            self.assertEqual(t_out["overall_verdict"], "BLOCK_REMEDIATE")

            v_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/analyze/vision",
                data=json.dumps({"image_data_url": _tiny_png_data_url(), "context_note": "Xid 79 bus drop"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            v_out = json.loads(urllib.request.urlopen(v_req).read())
            self.assertEqual(v_out["severity"], "FATAL_RMA")

            html = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8")
            self.assertIn("ROOFLINEOPS", html)
        finally:
            server.shutdown()
            server.server_close()

    def test_nemotron_3_multi_tier_routing_scales_with_severity(self) -> None:
        clean = run_autonomous_triage(scenario="healthy_hgx_h200_nebius", gpu_id="h200_sxm", num_gpus=8)
        self.assertEqual(clean["routing_decision"]["tier"], "NANO")
        self.assertEqual(clean["routing_decision"]["cost_savings_vs_ultra_pct"], 82)
        self.assertEqual(clean["goodput_impact"]["goodput_pct"], 100.0)
        self.assertEqual(clean["goodput_impact"]["fleet_64gpu_waste_usd_day"], 0.0)

        strag = run_autonomous_triage(scenario="straggler_thermal_gpu5", gpu_id="h200_sxm", num_gpus=8)
        self.assertEqual(strag["routing_decision"]["tier"], "SUPER")
        self.assertLess(strag["goodput_impact"]["goodput_pct"], 85.0)
        self.assertGreater(strag["goodput_impact"]["fleet_64gpu_waste_usd_day"], 500.0)
        self.assertTrue(strag["roofline_simulation"]["performance"]["slo_pass"])

        fatal = run_autonomous_triage(scenario="xid79_nvlink_hgx_fault", gpu_id="h200_sxm", num_gpus=8)
        self.assertEqual(fatal["routing_decision"]["tier"], "ULTRA")
        self.assertEqual(fatal["goodput_impact"]["goodput_pct"], 0.0)

    def test_ttft_tpot_slo_and_nccl_busbw_parser(self) -> None:
        rf = simulate_roofline(gpu_id="h200_sxm", num_gpus=8, model_id="nemotron_3_super_120b")
        self.assertGreater(rf["performance"]["ttft_ms"], 10.0)
        self.assertGreater(rf["performance"]["tpot_ms"], 0.1)
        self.assertIn("slo_pass", rf["performance"])

        nccl = parse_nccl_busbw_log(SAMPLE_NCCL_LOG, gpu_id="h200_sxm")
        self.assertEqual(nccl["verdict"], "DEGRADED_FABRIC")
        self.assertAlmostEqual(nccl["peak_busbw_gbs"], 331.29, places=1)
        hw = run_hardware_audit(scenario="straggler_thermal_gpu5")
        self.assertIn("DCGM_FI_DEV_XID_ERRORS", hw["runbook"]["prometheus"])
        self.assertIn("ROOFLINEOPS_PROLOG_GATE_FAIL", hw["runbook"]["slurm_prolog"])
        self.assertIn("NvidiaXidFatalRMA", hw["runbook"]["k8s_npd"])

    def test_verification_receipt_recovery_loop_and_fleet_pareto(self) -> None:
        rec = verify_replacement_recovery(faulty_scenario="straggler_thermal_gpu5", gpu_id="h200_sxm", num_gpus=8)
        self.assertEqual(rec["receipt_before"]["status"], "REFUSE_DEPLOY")
        self.assertEqual(rec["receipt_after"]["status"], "VERIFIED_DEPLOY")
        self.assertEqual(len(rec["receipt_after"]["receipt_sha256"]), 16)
        self.assertGreater(rec["fleet_usd_recovered_per_day"], 500.0)
        self.assertEqual(rec["tier_before"], "SUPER")
        self.assertEqual(rec["tier_after"], "NANO")

        sweep = simulate_batch_sweep(gpu_id="h200_sxm", num_gpus=8, model_id="nemotron_3_super_120b")
        self.assertEqual(len(sweep["points"]), 8)
        self.assertIsNotNone(sweep["optimal_batch"])

        fleet = compare_nebius_nvidia_fleet(model_id="nemotron_3_super_120b")
        self.assertEqual(len(fleet), 5)
        self.assertEqual(sum(1 for r in fleet if r["pareto_optimal"]), 1)


if __name__ == "__main__":
    unittest.main()
