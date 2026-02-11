## Dependencies and Installation
- Python 3.8.13, PyTorch = 1.11.0
- Run the following commands in your terminal:

  `conda env create -f env.yaml`  

  `conda activate pyt_env`

## Get Started
#### Training
1. Run `python LBFGS_R.py`

- The results and running logs will be saved in 'results/'

## Notion
- 图像尺寸对结果有影响，尺寸越大，结果越好, 建议用3090去跑并将显存拉满.
- 消毒的图像上面存在对抗性纹理,质量普遍低于隐写的图像质量.
- 解码器的参数是随机数,用种子初始化,不同的种子对结果影响很大.如果一个种子的效果差,可以切换随机种子重新初始化解码器的参数.
- 预训练的消毒模型需要保存为字典,再加载 `torch.save({'downup': model_downup.state_dict(), 'denoise': model_deno.state_dict()}, os.path.join(args.m_path, "best.pth"))`
- 如果需要隐写分析实验,再找我,有应对策略(但是我觉得不用).
 

