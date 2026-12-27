"""Deterministic unit, Xid/XML forensics, MCP JSON-RPC & HTTP E2E tests for RooflineOps v2."""

import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

from rooflineops.agent import run_autonomous_triage, verify_replacement_recovery
from rooflineops.gpu_gate import run_hardware_audit
from rooflineops.mcp_server import handle_rpc_request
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


class TestRooflineOpsV2(unittest.TestCase):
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
        oom = simulate_roofline(gpu_id="rtx_3090", num_gpus=1, model_id="qwen3_14b", weight_bpw=8.0, kv_precision="fp16", context_len=65536, batch_size=1, os_mode="windows_desktop")
        self.assertEqual(oom["verdict"], "FAIL_OOM")
        fixed = simulate_roofline(gpu_id="rtx_3090", num_gpus=1, model_id="qwen3_14b", weight_bpw=8.0, kv_precision="int8", context_len=65536, batch_size=1, os_mode="headless_linux")
        self.assertEqual(fixed["verdict"], "PASS")

    def test_mcp_jsonrpc_6_tools(self) -> None:
        listed = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        names = [t["name"] for t in listed["result"]["tools"]]
        self.assertEqual(len(names), 6)
        self.assertIn("parse_xid_dmesg", names)
        self.assertIn("parse_nvidia_smi_xml", names)
        self.assertIn("parse_nccl_busbw", names)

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

    def test_http_workbench_v2_end_to_end(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            cat = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/catalog").read())
            self.assertIn("api.tokenfactory.nebius.com", cat["nebius"]["base_url"])

            t_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/triage",
                data=json.dumps({"scenario": "xid79_nvlink_hgx_fault", "gpu_id": "h200_sxm", "num_gpus": 8}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t_out = json.loads(urllib.request.urlopen(t_req).read())
            self.assertEqual(t_out["overall_verdict"], "BLOCK_REMEDIATE")

            x_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/parse/xml",
                data=json.dumps({"xml_text": SAMPLE_NVIDIA_SMI_XML}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            x_out = json.loads(urllib.request.urlopen(x_req).read())
            self.assertEqual(x_out["worst_severity"], "FATAL_RMA")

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
