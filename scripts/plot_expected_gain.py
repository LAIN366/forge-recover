import matplotlib.pyplot as plt
from matplotlib import font_manager


font_path = "/home/lain/.local/share/fonts/msyh.ttc"
font_manager.fontManager.addfont(font_path)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()

severity = [0.5, 1.0, 1.5]
series = {
    "任务图": ([10, 7, 3], "#3498db"),
    "信念图": ([53, 43, 31], "#e67e22"),
    "信念协作任务图": ([68, 56, 43], "#c0392b"),
}

figure, axis = plt.subplots(figsize=(8, 5))
for name, (values, color) in series.items():
    axis.plot(severity, values, "o-", linewidth=2.4, markersize=7, label=name, color=color)
axis.set_title("不同滑落严重度下的方法性能预期趋势（待实验验证）")
axis.set_xlabel("滑落严重度")
axis.set_ylabel("相对固定 FSM 的成功率增益（百分点）")
axis.set_xticks(severity)
axis.set_ylim(0, 80)
axis.grid(alpha=0.25)
axis.legend()
figure.text(0.5, 0.01, "注：概念性目标曲线，非实验测量结果", ha="center", color="#555555")
figure.tight_layout(rect=(0, 0.04, 1, 1))
figure.savefig("results/expected_success_gain.png", dpi=220)
