"""
ComfyUI-BatchPromptExporter 测试
"""
import sys, os, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_loading():
    """TEST 1: 节点注册"""
    print("=" * 50, "\nTEST 1: 节点注册\n" + "=" * 50)
    import importlib
    mod = importlib.import_module("__init__")
    m = mod.NODE_CLASS_MAPPINGS
    assert "BatchImageVideoLoader" in m
    assert "BatchTextExporter" in m
    for name, cls in m.items():
        assert hasattr(cls, "INPUT_TYPES")
        assert hasattr(cls, "FUNCTION")
        assert hasattr(cls, getattr(cls, "FUNCTION")), f"{name} 缺少 {cls.FUNCTION}"
        print(f"  {name}: OK")
    print("  PASS\n")
    return True


def test_loader():
    """TEST 2: 加载图像"""
    print("=" * 50, "\nTEST 2: 加载图像\n" + "=" * 50)
    from __init__ import BatchImageVideoLoader
    from PIL import Image
    import numpy as np, torch

    loader = BatchImageVideoLoader()
    tmpdir = tempfile.mkdtemp()
    try:
        names = ["1 (1)", "1 (2)", "1 (3)", "1 (4)", "1 (5)"]
        for n in names:
            Image.fromarray(np.random.randint(0, 255, (32, 48, 3), dtype=np.uint8)).save(
                os.path.join(tmpdir, f"{n}.jpg"))

        images, masks, filenames, count = loader.load(tmpdir)
        assert count == 5
        assert len(images) == 5 and len(filenames) == 5
        for fn in filenames:
            assert fn in names
        print(f"  加载 {count} 项: {filenames}")
    finally:
        shutil.rmtree(tmpdir)
    print("  PASS\n")
    return True


def test_export_single():
    """TEST 3: 导出（模拟 ComfyUI 逐条调用，无 INPUT_IS_LIST）"""
    print("=" * 50, "\nTEST 3: 逐条导出\n" + "=" * 50)
    from __init__ import BatchTextExporter
    exporter = BatchTextExporter()

    tmpdir = tempfile.mkdtemp()
    try:
        # ComfyUI 无 INPUT_IS_LIST 时，逐条调用 export(text, filename, ...)
        # 每个 text 和 filename 都是 str
        pairs = [
            ("1girl, underwear", "1 (1)"),
            ("1girl, dress", "1 (2)"),
            ("1girl, swimsuit", "1 (3)"),
            ("close-up, face", "1 (4)"),
            ("full body, sunset", "1 (5)"),
        ]
        for text, filename in pairs:
            (report,) = exporter.export(text, filename, tmpdir, True, "utf-8")
            print(f"  {filename}: {report}")

        txt_files = sorted([f for f in os.listdir(tmpdir) if f.endswith(".txt")])
        assert len(txt_files) == 5, f"应有 5 个: {txt_files}"
        # 验证内容
        with open(os.path.join(tmpdir, "1 (1).txt"), "r") as f:
            assert f.read() == "1girl, underwear"
        print(f"  文件: {txt_files}")
    finally:
        shutil.rmtree(tmpdir)
    print("  PASS\n")
    return True


def test_export_batch():
    """TEST 4: 导出（列表输入）"""
    print("=" * 50, "\nTEST 4: 批量导出\n" + "=" * 50)
    from __init__ import BatchTextExporter
    exporter = BatchTextExporter()

    tmpdir = tempfile.mkdtemp()
    try:
        texts = ["tag_a", "tag_b", "tag_c"]
        filenames = ["photo1", "photo2", "photo3"]
        (report,) = exporter.export(texts, filenames, tmpdir)
        assert "3 保存" in report
        for fn in filenames:
            assert os.path.isfile(os.path.join(tmpdir, f"{fn}.txt"))
        print(f"  {report}")
    finally:
        shutil.rmtree(tmpdir)
    print("  PASS\n")
    return True


def test_no_extra_files():
    """TEST 5: texts > filenames 时不生成多余文件"""
    print("=" * 50, "\nTEST 5: 不生成多余文件\n" + "=" * 50)
    from __init__ import BatchTextExporter
    exporter = BatchTextExporter()

    tmpdir = tempfile.mkdtemp()
    try:
        texts = ["t1", "t2", "t3", "t4", "t5", "extra1", "extra2"]
        filenames = ["1 (1)", "1 (2)", "1 (3)", "1 (4)", "1 (5)"]
        (report,) = exporter.export(texts, filenames, tmpdir)
        all_files = os.listdir(tmpdir)
        assert len(all_files) == 5, f"应只有 5 个: {all_files}"
        for f in all_files:
            assert "item_" not in f
        print(f"  7 texts + 5 filenames -> 只导出 5: OK")
    finally:
        shutil.rmtree(tmpdir)
    print("  PASS\n")
    return True


def test_full_pipeline():
    """TEST 6: 完整流程"""
    print("=" * 50, "\nTEST 6: 完整流程\n" + "=" * 50)
    from __init__ import BatchImageVideoLoader, BatchTextExporter
    from PIL import Image
    import numpy as np

    loader = BatchImageVideoLoader()
    exporter = BatchTextExporter()
    img_dir = tempfile.mkdtemp()
    out_dir = tempfile.mkdtemp()
    try:
        names = ["1 (1)", "1 (2)", "1 (3)", "1 (4)", "1 (5)"]
        for n in names:
            Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)).save(
                os.path.join(img_dir, f"{n}.jpg"))

        images, masks, filenames, count = loader.load(img_dir)
        tags = [f"tag_for_{fn}" for fn in filenames]
        (report,) = exporter.export(tags, filenames, out_dir)
        assert f"{count} 保存" in report

        all_out = os.listdir(out_dir)
        assert len(all_out) == count
        for fn in filenames:
            with open(os.path.join(out_dir, f"{fn}.txt")) as f:
                assert f.read() == f"tag_for_{fn}"
            print(f"    {fn}.jpg <-> {fn}.txt OK")
    finally:
        shutil.rmtree(img_dir)
        shutil.rmtree(out_dir)
    print("  PASS\n")
    return True


if __name__ == "__main__":
    import torch
    tests = [
        ("节点注册", test_loading),
        ("加载图像", test_loader),
        ("逐条导出", test_export_single),
        ("批量导出", test_export_batch),
        ("无多余文件", test_no_extra_files),
        ("完整流程", test_full_pipeline),
    ]
    results = []
    for name, func in tests:
        try:
            results.append((name, func()))
        except Exception:
            import traceback; traceback.print_exc()
            results.append((name, False))

    print("=" * 50, "\n总结\n" + "=" * 50)
    all_pass = True
    for name, ok in results:
        print(f"  {name}: {'PASS' if ok else 'FAIL'}")
        if not ok: all_pass = False
    print("=" * 50)
    print("全部通过!" if all_pass else "有测试失败!")
    sys.exit(0 if all_pass else 1)
