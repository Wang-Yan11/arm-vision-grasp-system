"""Stage 1 自动化冒烟测试：验证合法配置能加载、危险配置能被立刻拦截！"""

from pathlib import Path
import copy
import yaml

from src.config_loader import load_and_validate_config

ROOT = Path(__file__).resolve().parent.parent


def test_default_sim_config_passes() -> None:
    cfg = load_and_validate_config(ROOT / "configs" / "sim_v1.yaml")
    assert cfg["arm"]["mode"] == "sim"
    assert cfg["arm"]["workspace_bounds_m"]["z_min_m"] >= 0.0
    print("[PASS] 默认安全配置 sim_v1.yaml 通过安检！")


def test_unsafe_z_min_is_blocked(tmp_path: Path) -> None:
    base_cfg = load_and_validate_config(ROOT / "configs" / "sim_v1.yaml")
    bad_cfg = copy.deepcopy(base_cfg)
    bad_cfg["arm"]["workspace_bounds_m"]["z_min_m"] = -0.05  # 故意写成负数（会砸桌！）

    bad_file = tmp_path / "bad_z.yaml"
    bad_file.write_text(yaml.safe_dump(bad_cfg, allow_unicode=True), encoding="utf-8")

    try:
        load_and_validate_config(bad_file)
    except ValueError as err:
        assert "撞桌风险" in str(err)
        print(f"[PASS] 危险负高度被成功拦截：{err}")
        return
    raise AssertionError("本应拦截 z_min_m < 0，但却放行了！")


if __name__ == "__main__":
    import tempfile

    test_default_sim_config_passes()
    with tempfile.TemporaryDirectory() as d:
        test_unsafe_z_min_is_blocked(Path(d))
    print("\n🎉 Stage 1 全部自动化安检测试通过！")
