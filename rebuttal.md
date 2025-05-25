# Response to Reviewer cfdt:

We deeply appreciate your thoughtful review of our manuscript. Your feedback has helped us identify areas for improvement and clarification. Below are our responses to your specific questions and concerns:

> **Q1:The validity of CSDI model results seems questionable, as the showcased results don't appear to be correctly fitted.**
> 
**A1:** While the visualizations may suggest CSDI struggles with temporal periodicity, our experimental results show it outperforms several baselines like LightTS, Informer, and Reformer across multiple datasets. We faithfully **replicated the official CSDI implementation** for our forecasting task, and the performance results are genuine. The complete training logs and implementation details are available for verification in our Repo(https://anonymous.4open.science/r/LDM4TS-53FB/logs/CSDI).

>**Q2: The term "temporal conditioning" appears in the ablation study section but is not mentioned earlier in the paper.**
>
**A2:** We sincerely apologize for this typo. "Temporal conditioning (TC)" in Table 5's caption should read **"Textual conditioning (TC)"** to maintain consistency with our methodology section. We have followed your advice to corrected this in our revised manuscript.

>**Q2: The effectiveness of visual encoding is not clearly demonstrated in Figure 5 and could be better illustrated.**
>
**A3:** Thank you for this valuable suggestion. We have enhanced the clarity of our visual representations by:
1. We have expanded Appendix C.2 with detailed explanations for each visual representation method, clarifying how each encoding captures different aspects of temporal patterns.
2. We have added two additional visual transformation methods **(STFT and Wavelets)**[1,2] to our implementation, along with:
- Theoretical explanations of their complementary nature in Appx. F.
- **New Ablation study results** demonstrating their contribution in Table 5.
- Updated related implementations (STFT and Wavelets) in our anonymous Repo(https://anonymous.4open.science/r/LDM4TS-53FB/src/LDM4TS/model.py).
3. Including a **new visualization** demonstrating how these representations collectively contribute to forecasting capabilities.

>**Q4: In the ablation study, the results show that the temporal encoder has the greatest impact on model performance, and the method it employs is similar to that of PatchTST. However, the paper currently does not include PatchTST in the scope of comparative discussion.**
>
**A4:** We add comparison experiments below. For space reasons, I will only show a portion of the average metrics predicted by our model with PatchTST under the same settings, and the specific experimental results have been updated in the main text. The comparison shows that our LDM4TS model demonstrates competitive and often superior performance compared to PatchTST:

### Long-term forecasting:
| Dataset     | Method      | MSE    |MAE
| - | - |-|-
| ETTh1       | LDM4TS      |**0.443**   |0.454
|             | PatchTST    |0.449	 |**0.449**
| ETTh2       | LDM4TS      |**0.387**   |0.427
|             | PatchTST    |0.408	 |**0.425**
| ETTm1       | LDM4TS      |**0.352**   |**0.387**
|             | PatchTST    |0.387	 |0.401
| Weather     | LDM4TS      |**0.229**   |**0.277**
|             | PatchTST    |0.258	 |0.281

### Few-shot learning on 10% training data:
| Dataset     | Method      | MSE    |MAE
| - | - |-|-
| ETTh1       | LDM4TS      |**0.471**   |**0.468**
|             | PatchTST    |0.633   |0.542
| ETTm1       | LDM4TS      |**0.371**   |**0.393**
|             | PatchTST    |0.415	 |0.431
| Weather     | LDM4TS      |**0.229**   |**0.276**
|             | PatchTST    |0.241	 |0.279
| ECL         | LDM4TS      |**0.172**   |**0.275**
|             | PatchTST    |0.180	 |0.269


### Few-shot learning on 5% training data:
| Dataset     | Method      | MSE    |MAE
| - | - |-|-
| ETTh1       | LDM4TS      |**0.458**   |**0.456**
|             | PatchTST    |0.687   |0.722
| ETTh2       | LDM4TS      |**0.496**   |**0.470**
|             | PatchTST    |0.827	 |0.615
| ETTm1       | LDM4TS      |**0.407**   |**0.412**
|             | PatchTST    |0.526	 |0.476
| ETTm2       | LDM4TS      |**0.311**   |**0.353**
|             | PatchTST    |0.315	 |0.353
| Weather     | LDM4TS      |**0.258**   |**0.294**
|             | PatchTST    |0.269	 |0.303

We sincerely appreciate your constructive feedback, which has helped us improve the clarity and robustness of our manuscript. Our work introduces a novel framework integrating visual models with time series forecasting and **pioneers both multi-view transformations and latent diffusion applications in this domain**. We believe these improvements address your concerns while maintaining the core contributions of our approach.

### Reference:
[1] Signal estimation from modified short-time Fourier transform.

[2] The wavelet transform, time-frequency localization and signal analysis.








# Response to Reviewer wBsp:

We sincerely appreciate your thoughtful review. Your questions have helped improve our paper significantly. Below are our responses to your specific points:

>**Q1: It would be good to have additional discussions of other transformations such as STFT and wavelets included in the paper.**
>
**A1:** Thank you for this excellent suggestion. We have expanded our framework to include STFT[1] and Wavelet[2] transformations as additional visual encoding methods along with:
- **Theoretical explanations** of their complementary nature in Appx. F.
- **New Ablation study results** demonstrating their contribution in Table 5.
- Updated related **implementations** (STFT and Wavelets) in our Repo.

>**Q2: I might have missed this but regarding visual encoding effectiveness: where is the 24.2% reduction in MSE compared to using any single encoding method shown? (page 7, line 375).**
>
**A2:** The **24.2%** result has been revised to **" ranging from 5.6% to 7.5% "**  based on improved transformation methods. These updated metrics stem from our ablation experiments on the Weather dataset. The detailed experimental logs and results will be made available in our anonymous Repo(https://anonymous.4open.science/r/LDM4TS-53FB/logs/LDM4TS/ablation/LDM4TS_weather_without_gaf.txt).

| Method | LDM4TS |  | w/o SEG |  | w/o GAF |  | w/o RP|   |
| --     |--|--      |--|--       |--|--       |--|--
| Horizon| MSE | MAE | MSE | MAE  | MSE | MAE  |MSE | MAE |
| 96      | 0.154 | 0.210 | 0.161 | 0.214 | 0.161 | 0.214 | 0.161 | 0.214
| 192     | 0.199 | 0.251 | 0.211 | 0.259 | 0.211 | 0.259 | 0.211 | 0.259
| 336     | 0.245 | 0.294 | 0.280 | 0.311 | 0.265 | 0.300 | 0.269 | 0.304
| 720     | 0.318 | 0.353 | 0.331 | 0.348 | 0.330 | 0.345 | 0.344 | 0.360
| Avg     | 0.229 | 0.277 | 0.246 | 0.283 | 0.242 | 0.279 | 0.246 | 0.284
| %Deg    | – | – | 7.30%↑| 2.12%↑| 5.60%↑ | 0.81%↑ | 7.51%↑| 2.50%↑

>**Q3: Typo: Table 5 caption, TC should refer to text conditioning, not temporal conditioning.**
>
**A3:** We sincerely apologize for this Typo. **"TC" should refer to "textual conditioning"** rather than "temporal conditioning" in the Table 5 caption. We have followed your advice to correct it in the revised manuscript and thank you for your careful reading.

>**Q4: Can you elaborate why TC drops performance? Could it be that the text has numbers and BERT might have difficulty encoding the numbers correctly?**
>
**A4:** This is an excellent question. There was a slight drop when using text conditioning (TC), which was unexpected and worthy of deeper investigation, so I put it in the ablation experiment hoping to provoke thought and discussion. I took your advice to do the ablation experiments using TC without numbers **on the ETTh1 dataset**, as well as using the other language models[3,4] to completely **replace the conditional fusion part**. The results of the experiment are as follows:
| Methods | with TC |  | w/o TC |  | TC w/o number |  | bert-based |  | gpt2-small |  | roberta-based |  |
|--|--|--|--------|--|-------|--|-----|--|-----|--|--------|--|
| Horizon  | MSE     | MAE     | MSE    | MAE     | MSE          | MAE     | MSE        | MAE     | MSE        | MAE     | MSE           | MAE     |
| 96      | 0.388   | 0.411   | 0.426  | 0.433   | 0.425        | 0.433   | 0.527      | 0.465   | 0.483      | 0.455   | 0.544         | 0.480   |
| 192     | 0.412   | 0.430   | 0.425  | 0.444   | 0.439        | 0.448   | 0.526      | 0.491   | 0.527      | 0.479   | 0.462         | 0.470   |
| 336     | 0.471   | 0.473   | 0.479  | 0.472   | 0.461        | 0.455   | 0.666      | 0.592   | 0.456      | 0.469   | 0.521         | 0.484   |
| 720     | 0.501   | 0.502   | 0.769  | 0.592   | 0.710        | 0.577   | 1.652      | 0.962   | 1.041      | 0.737   | 1.097         | 0.732   |
| Avg     | 0.443   | 0.454   | 0.525  | 0.485   | 0.509        | 0.479   | 0.843      | 0.627   | 0.627      | 0.535   | 0.656         | 0.542   |

Experiments have shown that TC with numeric encoding works better. Language models can indeed help models to improve their predictions, but only if the right model and encoding strategy are chosen. So far modeling time-series data using language models is still a challenge. We will later improve Table 5 and we will discuss this in more detail in the improved paper.

For all **undiscussed references**, we have followed your suggestion to discuss them in the current version. We sincerely thank you for your constructive feedback, which has significantly contributed to improving our manuscript and model designs.

### Reference:
[1] Signal estimation from modified short-time Fourier transform.

[2] The wavelet transform, time-frequency localization and signal analysis.

[3] Language models are unsupervised multitask learners

[4] RoBERTa: A Robustly Optimized BERT Pretraining Approach.





# Response to Reviewer 9e3M
We deeply appreciate your thorough review and insightful comments. Below, we address each of your concerns in detail:

>**Q1: ... the authors lack strong evidence to prove that multi-view is better than single-view...**
>
**A1:** Perhaps there was a misunderstanding of our central claim. We acknowledge that single-view methods can achieve good performance on their own. However, our experimental evidence suggests that our strategy of using multiple complementary transformation approaches provides greater benefits. In Appx. F, we have provided a theoretical analysis of how multi-view transformation captures different aspects of temporal patterns. This complementarity is further validated by our experiments (expended in **A2 of Response to Reviewer wBsp**).

>**Q2: ...the authors used a very complex method (110M BERT) to encode very simple statistical information (just a few numbers)...**
>
**A2:** The real benefit is that our framework has the flexibility to access language models and learn through semantic information and conditional fusion. We use a **frozen language model** to extract semantic information with little impact on efficiency. We also supplemented ablation experiments with helpful **bert-based TC** to improve predictions on ETTh1 dataset. Our experimental explanation of this can be found in **A4 of Response to Reviewer wBsp**.

>**Q3: ...LDM4TS does not seem to achieve the so-called "temporal reasoning" either. Like existing methods...**
>
**A3:** You raise a valid point about our claims regarding temporal reasoning. We have **revised this section** to more accurately reflect our challenges:
```
(i) Most existing methods based on single-view transformation may not fully capture the complex temporal dynamics inherent in time series data, which necessitates a multi-view complementary strategy that can extract diverse structural patterns simultaneously; (ii) The integration of uncertainty quantification and probabilistic forecasting remains largely unexplored in vision-based approaches, which can be addressed through a unified framework that synergistically integrates the complementary strengths of visual representations, diffusion models, and temporal modeling.
```

>**Q4: For methods, as mentioned before, I believe this method is overly complex. ...failing to capture the intrinsic patterns of time series.**
>
**A4:** We'd like to clarify that in Figure 6(a), the average MAE (cyan line) shows that the model achieves **optimal performance at moderate input lengths (around 512 timesteps)** rather than decreasing monotonically with input length.

>**Q5: Using point forecasting metrics (MSE and MAE) to evaluate a generative model is inappropriate, and probabilistic metrics would be more suitable.**
>
**A5:** While LDMs are indeed probabilistic in nature, our framework uses this process primarily as a vision representation learning with the final output being a deterministic point forecast.

>**Q6: The compared baselines are outdated and weak. At least PatchTST,...should be included in the comparison.**
>
**A6:** We have expanded our comparison to include PatchTST. For space reasons, the results can be viewed in **A4 of the Response to Reviewer cfdt**. We'll put all the results in an improved paper.

>**Q7: Many symbols in the paper are not clearly defined, such as $\epsilon$ (eq1), p (eq2), etc. Additionally, T appears with duplicate definitions in eq2 and eq10.**
>
**A7:** We apologize for the notation oversights. We've clarified:
- In Eq. 1, $\epsilon$ is a small constant (1e-8) added to prevent division by zero during normalization. I thought that $\epsilon$ had only one meaning mathematically, and therefore did not define it in the paper. 
- In Eq. 2, $p = ⌈L/T⌉$ represents the padding length when dividing the time series into segments of length $T$.
- $T$ represents the periodicity parameter in Eq. 2 and the number of diffusion steps in Eq. 10 respectively.

>**Q8: 1)Many symbols in the paper are not clearly defined...... 2) The approach to handling multivariable data is quite peculiar......**
>
**A8:** 1) This design retains **channel-independent** information through the temporal path while capturing **global patterns** through the visual path using average. And then makes full use of both modal information through adaptive fusion, ultimately achieving accurate predictions for each channel. 2) Thank you for pointing out that dimension $d$ is placed in the second dimension. This dimension order is generally rearranged in order to **keep the channel-independent** during the process of many models.

These issues are not fatal and will be addressed in our manuscript. We gratefully hope our responses provided above can adequately address concerns and questions.










# Response to Reviewer 8tsZ

Thank you for your detailed and thoughtful review. Below are our responses to your specific concerns:

>**Q1: 1)The very fundamental question is whether the vision transformation and latent diffusion are performed to input X or output Y. According to Algorithm 1 in Appendix E, only the input X is transformed into an image input $I$ and reconstructed through latent diffusion to get $I_{rec}$. $I_{rec}$ is used for the final prediction. 2)If so, why not just use the clean I? 3)What are the role and functionality of diffusion?**
>
**A1:** 1)The latent diffusion is indeed applied after the input $X$ transforms into visual representations $I$. 2)Our ablation studies in **Table 5** demonstrate that the diffusion process provides a substantial improvement compared to directly using clean visual representations. 3)Time series forecasting inherently involves uncertainties, and after transforming time series data into visual representations, latent diffusion becomes a natural and effective tool for modeling these image-like data and offers several important benefits like uncertainty modeling, denoising capabilities, and enhanced generalization.

>**Q2: If the diffusion model is applied to input X, using conditions extracted from clean X is improper, as one can not reconstruct an image with the clean image as the condition. Moreover, the conditions in Algorithm 1 are inconsistent with those in Eq. 7.**
>
**A2:**  **The framework's input is $X$ and the diffusion model's input is $I$.** Eq. 7 indeed reflects our code implementation. The FusionLayer contains a cross-attention mechanism and MLP correctly applies the conditions to the latent variable z. I apologize for the confusing pseudocode.

>**Q3: The training objective should be placed in the main text, as it's hard to understand how to combine diffusion and forecasting objectives.**
>

**A3:** Thank you for highlighting this important issue. We have followed your correction to replace Eq. 13 in our revised paper with:
$$
\mathcal{L}_{pred} = ||Ŷ - Y||²
$$
The key insight is that LDM4TS uses LDM primarily as a representation learning tool rather than for generating probability distributions. While diffusion models typically optimize for noise prediction and reconstruction with probability, our implementation leverages the diffusion process to extract rich features from visual representations, which are then used for deterministic forecasting.

>**Q4: The baselines for comparison are out of date as most recent patch-based models (e.g. PatchTST) are not compared.**
>
**A4:** We have expanded our baseline comparisons to PatchTST. For space reasons, the results can be viewed in **A4 of the Response to Reviewer cfdt**. We'll put all the results in an improved paper.

>**Q5: Even for the selected baselines, some results remain questionable. For example, MSE and MAE of DLinear in Table 1 are much higher than those reported by other works.**
>
**A5:** We acknowledge that the discrepancy came from the randomization of internal parameters, and we confirm that this result is **accurate and acceptable** following our checks. The **experimental scripts and training logs** are available in our anonymous Repo(https://anonymous.4open.science/r/LDM4TS-53FB/logs/DLinear).

>**Q6: I recommend performing the ablation study using only the temporal to demonstrate the necessity of diffusion.**
>
**A6:** Thank you for this valuable suggestion. We have conducted the recommended ablation study, adding **"only_TP" (temporal projection only)** results to Table 5. As shown below, our vision-enhanced approach consistently outperforms the temporal-only baseline across all prediction horizons.

| Method | LDM4TS |  | only TP |  |
| --     |--|--      |--|--   
| Horizon| MSE | MAE | MSE | MAE  |
| 96      | 0.154 | 0.210 | 0.159 | 0.210 
| 192     | 0.199 | 0.251 | 0.208 | 0.258
| 336     | 0.245 | 0.294 | 0.268 | 0.302
| 720     | 0.318 | 0.353 | 0.334 | 0.350
| Avg     | 0.229 | 0.277 | 0.242 | 0.280
| %Deg    | –     | –     | 5.81%↑ | 1.00%↑


>**Q7: Which pre-trained vision latent diffusion model is used in experiments?**
>
**A7:** As mentioned in Appendix D.1, We utilize the pre-trained **stable-diffusion-v1-4** model as our AutoEncoder. This pre-trained model is frozen while UNet and conditioning parts are learnable. Our framework can flexibly accommodate other pre-trained latent diffusion models.

>**Q8: The ablation study in Table 5 shows that the textual condition is harmful to prediction accuracy.**
>
**A8:** We thought that pointing out the harmfulness of semantic information is an interesting and worthwhile study, so I show this in Table 5. A detailed explanation of this section can be found in **A4 of the Response to Reviewer wBsp**.

We sincerely thank you for your insightful comments and questions, which have significantly improved the clarity and technical soundness of our paper.








-----分割线，废弃回复--------
**Q3: The training objective should be placed in the main text, as it's hard to understand how to combine diffusion and forecasting objectives.**

**A3:** Thank you for your suggestion. I agree that understanding how we integrate the diffusion and forecasting objectives is essential for comprehending our approach. The core of our approach involves a two-part objective function:
$$
    \mathcal{L}_{diff} = \mathbb{E}_{z_0,\epsilon,t}[\|\epsilon - \epsilon_\theta(z_t,t,c_m)\|_2^2] + \lambda\mathcal{L}_{recon} \\
\mathcal{L}_{pred} = ||Ŷ - Y||² \\
\mathcal{L} = λ₁\mathcal{L}_{diff} + λ₂\mathcal{L}_{pred}
$$
We will add a concise explanation in the main text, with more detailed derivations in Appendix D.6 to analyze why it works.