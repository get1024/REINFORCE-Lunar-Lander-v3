# REINFORCE - LunarLander-v3

本项目使用 **REINFORCE** (Monte Carlo Policy Gradient) 算法解决了 Gymnasium 的 `LunarLander-v3` 环境任务。目标是控制登月舱平稳地降落在月球表面指定的着陆区。

![Demo](Lunar-Lander-v3.gif)

## 📂 文件结构

| 文件名 | 描述 |
| :--- | :--- |
| `reinforce.ipynb` | **训练代码**。包含 REINFORCE 算法实现及训练流程。 |
| `evaluate-reinforce.py` | **评估脚本**。加载预训练模型并进行可视化演示。 |
| `reinforce_LunarLander.pth` | **模型权重**。训练好的策略网络参数。 |
| `Lunal-Lander-v3.md` | 评估日志记录。 |

## 🚀 快速开始

### 1. 环境配置
本项目依赖 Python 3 和 PyTorch。请确保安装了以下依赖库：

```bash
pip install gymnasium[box2d] pygame torch numpy
```

### 2. 运行评估
加载预训练模型，查看登月舱着陆效果：

```bash
python evaluate-reinforce.py
```

### 3. 开始训练
打开 `reinforce.ipynb` (需要 Jupyter Notebook 环境)，按顺序执行单元格即可从零开始训练模型。

## 🧠 算法核心

**REINFORCE** 是一种基于蒙特卡洛采样的策略梯度算法。

*   **核心思想**: 
    *   通过采集完整的轨迹（Episode），计算回报（Return）。
    *   增加高回报轨迹中动作出现的概率，降低低回报动作的概率。
*   **网络结构**: 
    *   3 层全连接网络，使用 ReLU 激活。
    *   输出层使用 Softmax 输出动作概率分布。
*   **优化技巧**:
    *   **正交初始化 (Orthogonal Initialization)**: 帮助网络在训练初期保持梯度稳定。
    *   **Baseline (基线)**: (注：如果在代码中使用了 Baseline) 减小方差，加速收敛。

## 📊 实验结果

*   **平均奖励**: 265.79 (基于 10 个 Episode 的评估)
*   **表现**: 登月舱能够控制左右引擎保持平衡，并平稳降落在旗帜之间。

```bash
❯ python 'evaluate-reinforce.py'

Episode 0, reward: 262.32
Episode 1, reward: 277.49
Episode 2, reward: 286.52
Episode 3, reward: 313.95
Episode 4, reward: 146.15
Episode 5, reward: 267.39
Episode 6, reward: 256.07
Episode 7, reward: 327.82
Episode 8, reward: 267.35
Episode 9, reward: 252.83

Average reward over 10 episodes: 265.79
```

![Result](Lunar-Lander-v3.png)

## 🎮 键盘控制 (可选)
在 `reinforce.ipynb` 中还提供了一个手动控制的模式，您可以通过键盘方向键亲自尝试控制登月舱，体验任务难度。

单独运行 `reinforce.ipynb` 中的 Cell2，即可开启手动控制模式。
