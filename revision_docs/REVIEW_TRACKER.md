# REVIEW_TRACKER.md

Manuscript INFFUS-D-26-03131 (Information Fusion). Major Revision. Deadline 2026-09-25.
Reconstructed 2026-08-04 (git-tracked). 60 items: R1(12) R2(1) R3(9) R4(8) R5(4) R6(12) R7(14).
Class: EXP / CLARIFY / REBUT / WRITE. Status: pending/blocked/implemented/verified/author-needed.

## Reviewer 1
| ID | Sev | Class | 中文摘要 | Status |
|----|-----|-------|----------|--------|
| R1.1 | major | EXP+WRITE | 声称 8 变换但只用 SEG/GAF/RP，互补性仅凭直觉 | pending |
| R1.2 | major | EXP | 冻结自然图像 VAE 用于时序视图缺证据(需重构误差+对照) | pending |
| R1.3 | major | EXP | 文本条件号称语义但 prompt 主要是数值统计 | pending |
| R1.4 | critical | CLARIFY | zero-shot prompt 是否仅来自目标测试输入窗口(防泄漏) | pending |
| R1.5 | major | EXP | 未展示 gate 值分布/跨数据集行为 | pending |
| R1.6 | major | CLARIFY | 3.3 节仅 MSE vs Alg1 联合损失矛盾 | implemented(D0.5) |
| R1.7 | major | CLARIFY | freeze_ldm=True vs denoiser 可训练矛盾 | implemented(D0.4) |
| R1.8 | minor | WRITE | 数据集描述不一致 | pending |
| R1.9 | major | EXP | 统一 10 epoch 对强 baseline 可能欠训练 | pending |
| R1.10 | minor | WRITE | 文字错误 ETTm1→ETTh1 应为 ETTh2 | pending |
| R1.11 | major | EXP | Table 5 仅 Weather 消融支撑总体结论 | pending |
| R1.12 | major | EXP | 主表单次运行无 std/多种子 | pending |

## Reviewer 2
| R2.1 | minor | WRITE | 总体 minor revision(仍需单独回复) | pending |

## Reviewer 3
| ID | Sev | Class | 中文摘要 | Status |
|----|-----|-------|----------|--------|
| R3.1 | critical | CLARIFY+EXP | multi-source 定义不严谨，更像同源多表征 | pending |
| R3.2 | major | EXP | 概率预测不足支撑 calibrated，缺显式概率目标 | pending |
| R3.3 | major | EXP | 未证明采样分布匹配真实条件分布 | pending |
| R3.4 | major | EXP | 10 epoch 公平性存疑 | pending |
| R3.5 | major | EXP | 消融仅模块移除，应验证融合机制 | pending |
| R3.6 | major | WRITE | 文献综述偏颇缺批判 | pending |
| R3.7 | major | CLARIFY | 强主张证据不足需谨慎措辞 | pending |
| R3.8 | major | CLARIFY | 正文应给完整训练目标 | implemented(D0.5) |
| R3.9 | minor | WRITE | 6 vs 8 zero-shot 场景不一致 | pending |

## Reviewer 4
| ID | Sev | Class | 中文摘要 | Status |
|----|-----|-------|----------|--------|
| R4.1 | critical | CLARIFY | multi-source 误导(单序列变换) | pending |
| R4.2 | major | EXP | 未测试其他三视图组合 | pending |
| R4.3 | major | WRITE | 纳入 fusion taxonomy | pending |
| R4.4 | major | CLARIFY | Table 6 CRPS/QICE 叙事不一致 | pending |
| R4.5 | major | EXP+WRITE | Fig5a 最优 512 但主实验 96 未解释 | pending |
| R4.6 | major | EXP | robustness 无 view corruption 实验 | pending |
| R4.7 | major | WRITE | 排除 STFT/Wavelet/Mel/MTF 需说明 | pending |
| R4.8 | major | CLARIFY | GPT2/RoBERTa 优于 BERT 但 BERT 默认 | implemented(D0.6) |

## Reviewer 5
| ID | Sev | Class | 中文摘要 | Status |
|----|-----|-------|----------|--------|
| R5.1 | major | EXP | 冻结 VAE 需受控+fine-tuning 对比 | pending |
| R5.2 | major | EXP | baseline 多为 2023 前，需更新 SOTA + 更多不规则数据集 | pending |
| R5.3 | major | EXP | 未说明单次/多次，需 3-5 seeds mean±std | pending |
| R5.4 | major | WRITE | Figure 2 Latent Space 不清晰(z_T/FC/TC/箭头) | pending |

## Reviewer 6 (mostly WRITE)
| ID | Sev | Class | 中文摘要 | Status |
|----|-----|-------|----------|--------|
| R6.1 | major | WRITE | Abstract 缺关键信息需大改 | pending |
| R6.2 | minor | WRITE | 增加缩写表 | pending |
| R6.3 | minor | WRITE | 避免与标题重复关键词 | pending |
| R6.4 | major | WRITE | 文献综述太弱，说明 gap | pending |
| R6.5 | major | WRITE | 逐点突出新颖性 | pending |
| R6.6 | minor | WRITE | 避免引用堆砌 | pending |
| R6.7 | major | WRITE | 与已有研究差异 | pending |
| R6.8 | major | WRITE | 补充图(Fig4-9)必要性 | pending |
| R6.9 | major | WRITE | 数据与结果分析偏弱 | pending |
| R6.10 | major | WRITE | 补充局限性 | pending |
| R6.11 | major | WRITE | 结论加关键成果 | pending |
| R6.12 | major | WRITE | 结论补长期影响 | pending |

## Reviewer 7
| ID | Sev | Class | 中文摘要 | Status |
|----|-----|-------|----------|--------|
| R7.1 | critical | CLARIFY | multi-source 不成立，应为 multi-view | pending |
| R7.2 | critical | CLARIFY | 预测机制不清(masked future vs Alg1) | implemented(D0.3) |
| R7.3 | major | WRITE | 数学定义不一致(RP/GAF/forward) | pending |
| R7.4 | major | REBUT | 附录 I 理论无支撑，证明或删除 | pending |
| R7.5 | major | EXP | 冻结 VAE+scaling 未论证，需重构误差对比 | pending |
| R7.6 | major | CLARIFY | grayscale/freeze_ldm 实现不一致 | implemented(D0.4) |
| R7.7 | major | EXP | BERT 默认 vs Table9 矛盾，需数值 MLP 对比 | implemented(D0.6)+EXP |
| R7.8 | critical | EXP | few-shot MAE>sqrt(MSE) 不可能值需重算 | pending |
| R7.9 | critical | EXP | 无 std/CI/显著性 | pending |
| R7.10 | critical | EXP | baseline 公平性，非对齐值不可排名 | pending |
| R7.11 | major | EXP | 概率仅部分支撑，缺 coverage/reliability/NLL/seed | pending(predict_samples 已修) |
| R7.12 | major | EXP | robustness 夸大，Exchange 非不规则 | pending |
| R7.13 | major | EXP | efficiency 不完整(6.7M 排除冻结组件) | pending(已确认排除) |
| R7.14 | major | EXP | 消融限单数据集，数据集数量不一致 | pending |

## Triage (三分类)
- EXP ~27: R1.1-3,5,9,11,12; R3.2-5; R4.2,5,6; R5.1-3; R7.5,7,8-14.
- CLARIFY/WRITE ~30: R1.4,6,7,8,10; R2.1; R3.1,6-9; R4.1,3,4,7,8; R5.4; R6.*; R7.6.
- REBUT ~3: R7.3(部分), R7.4, R3.4/R1.9(公平性).
- 60 条 response letter 中仍逐条单独回复，绝不合并。
- 已 implemented(代码层): R1.6,R1.7,R3.8,R4.8,R7.2,R7.6,R7.7(部分),predict_samples for R7.11.

Full reviewer->code->exp->table/figure->LaTeX map in REVIEW_MAPPING.md.
