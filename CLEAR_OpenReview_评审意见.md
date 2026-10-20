# CLEAR 论文评审意见汇总（OpenReview 原文）

- 论文标题：CLEAR: Intent Consistency Learning with Intent-Graded Listwise Ranking for Multi-Intent Composed Image Retrieval
- 会议：AAAI 2027 Conference（Submission 15343）
- 来源：https://openreview.net/forum?id=twOPodmdpM
- 说明：以下评审内容均逐字摘自 OpenReview，未做任何修改。


---

## 一、论文决定（Paper Decision）

- 签名：Program Chairs（AAAI.org/2027/Conference/Program_Chairs）
- Note ID：VWBFxZKrCv
- 提交时间：2026-09-24 18:42:35 UTC
- 修改时间：2026-09-25 10:29:51 UTC

### title

Paper Decision

### decision

Reject

### comment

This paper did not advance to Phase 2 review for the AAAI-27 conference. The paper was reviewed by at least two human reviewers and at least one senior member of the program committee in Phase 1. In addition, papers with at least one positive review were examined by one program chair or associate program chair to ensure the rejection was justified. **This decision is final**. The provided reviews contain more detail, which we hope will be beneficial to the progress of this research.


---

## 二、评审意见 1（Program Committee F6BV）

- 签名：Program Committee F6BV（AAAI.org/2027/Conference/Submission15343/Program_Committee_F6BV）
- Note ID：5tR8Ctq8UZ
- 提交时间：2026-08-31 18:50:03 UTC
- 修改时间：2026-10-06 19:22:56 UTC

### title

Promising Multi-Intent CIR Framework with Strong Results but Limited Validation of Core Assumptions

### review

This paper studies multi-intent Composed Image Retrieval (CIR), where a modification text may contain multiple editing requirements. The authors identify two challenges: semantic interference among co-occurring intents and the lack of graded relevance supervision for candidates satisfying different portions of the query. To address them, the paper proposes CLEAR, which combines Intent Consistency Learning, an inter-intent orthogonality regularizer, and Intent-Graded Listwise Ranking. The consistency objective aligns the effect of an intent between isolated and compositional contexts, while the ranking objective constructs a hierarchical ordering among the target, full-query hard negatives, partial-intent negatives, reference-only negatives, and in-batch negatives. Experiments on FashionIQ and CIRR show competitive results, with particularly larger improvements on multi-intent FashionIQ queries.

### strengths

1. The paper explicitly studies multi-intent CIR rather than treating complex modification text as a single undifferentiated query. The single-/multi-intent analysis shows that existing methods degrade on multi-intent queries, motivating more explicit intent modeling.
2. Intent-level consistency addresses representation interference, while intent-graded ranking addresses coarse positive-negative supervision. The two components target different failure modes and fit naturally into the CIR training pipeline.
3. CLEAR improves the strongest reported FashionIQ AVG baseline from 65.73 to 67.20, and the improvement is particularly pronounced for multi-intent queries, where the gain over the strongest compared baseline reaches 2.47 AVG points.
4. Individual and leave-one-out ablations show that all three components contribute to some extent, with the listwise ranking component providing the largest gain

### weaknesses

1. The intent-graded relevance hierarchy is heuristic and not directly validated. The assumed ordering \(I^t \succ N^H \succ N^P \succ N^R \succ B^-\) is based on how negatives are mined rather than explicit intent-satisfaction annotations, so it is unclear whether these groups consistently reflect true relevance levels.
2. The LLM-based intent decomposition is under-specified and insufficiently evaluated. The method relies heavily on offline intent decomposition and weakened-query generation, but the paper provides limited details on the LLM, prompts, decomposition quality, robustness, and failure cases.
3. The methodological novelty is moderate. CLEAR mainly combines established techniques, including consistency regularization, orthogonality, hard-negative mining, and ListNet-style ranking, with the novelty primarily coming from their task-specific formulation for multi-intent CIR.
4. The evidence for the claimed intent-disentanglement mechanism is limited. Ablations show that most gains come from the ranking component, while IC/Orth provide relatively small improvements on some metrics, especially on CIRR, and there is no direct analysis showing that they actually reduce semantic entanglement.

### justification

The paper presents a clear and practically relevant formulation of multi-intent CIR, and the empirical results—especially the larger gains on multi-intent FashionIQ queries—are encouraging. However, my rating is mainly limited by two issues: the proposed intent-graded hierarchy is heuristic and not directly validated as reflecting true intent satisfaction, and the LLM-based intent decomposition, which is central to the method, is insufficiently specified and evaluated. In addition, the overall methodological novelty is moderate, and the evidence that the IC/Orth components actually reduce semantic entanglement is relatively limited compared with the stronger contribution of the ranking module. I would rate the paper higher if the authors provided direct validation of the relevance hierarchy, stronger evidence for the intent decomposition pipeline, and clearer mechanism-level support for the intent consistency/disentanglement claims.

### feedback

check weakeness part.

### rating

5

### confidence

3


---

## 三、评审意见 2（Program Committee ZQaU）

- 签名：Program Committee ZQaU（AAAI.org/2027/Conference/Submission15343/Program_Committee_ZQaU）
- Note ID：pEusvsQIjf
- 提交时间：2026-08-26 07:52:55 UTC
- 修改时间：2026-10-06 19:22:56 UTC

### title

Review of 15343

### review

This paper proposes CLEAR, a framework for multi-intent Composed Image Retrieval (CIR) that addresses two identified challenges: (1) entangled intent semantics where co-occurring editing intents interfere during query composition, and (2) lack of fine-grained relevance supervision since conventional contrastive objectives treat all non-target images equally negative. The authors introduce Intent Consistency Learning (ICL) with local/global consistency constraints and inter-intent orthogonality regularization to stabilize semantic effects across isolated and compositional contexts, coupled with Intent-Graded Listwise Ranking that organizes candidates into a hierarchy (target > full-query hard negatives > partial-intent negatives > reference-only negatives > in-batch negatives) and applies ListNet-style supervision. Experiments on FashionIQ and CIRR demonstrate consistent improvements over recent state-of-the-art methods, with notably larger gains on multi-intent queries

### strengths

1.	The authors point out that the modified text in the CIR task contains multiple different modification intentions, leading to semantic interleaving and mismatch.
2.	The authors propose the CLEAR method, which designs two complementary optimization objectives: firstly, it maintains intent semantics and promotes decoupling in isolated and multi-intent contexts through intent consistency learning; secondly, it establishes a reasonable relevance hierarchy based on the degree of intent satisfaction of candidate objects by sorting the intent hierarchy list.
3.	Extensive experiments on the FashionIQ and CIRR datasets show that this method outperforms existing benchmark methods on all metrics, and further in-depth analysis verifies its significant performance improvement in handling multi-intent queries.

### weaknesses

1.	Lack of key baseline comparisons: Sun et al. (2025) proposed CIR-LVLM [1], which explicitly models user intent using a large visual language model and mixed intent instructions, and achieved excellent results on the exact same benchmarks (FashionIQ and CIRR). Given that CLEAR's entire premise revolves around "intent consistency," it is similar to CIR-LVLM in its approach, both focusing on the processing of modified intent. Similarly, Li et al. (2026) proposed ConeSep [2], which analyzes NTC noise in CIR and proposes a cone-based geometric formula to decouple compositional semantics—directly competing with CLEAR's orthogonality approach.
2.	Current experimental support is still insufficient. It is recommended to supplement qualitative analysis, including success and failure cases and efficiency experiments, and compare with more benchmark methods to more intuitively demonstrate the advantages of this model in multi-intent retrieval tasks and objectively analyze its performance boundaries.
3.	The intent decomposition process based on the Large Language Model (LLM) lacks manual or automated review. Considering the illusion problem that is common in LLM, this may negatively affect the input quality of the subsequent intent consistency learning module. It is recommended to add a reliability review and error correction mechanism for the LLM-generated results, or to supplement the corresponding experimental verification.

[1] Sun Z, Jing D, Yang G, et al. Leveraging large vision-language model as user intent-aware encoder for composed image retrieval[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2025, 39(7): 7149-7157.
[2] Li Z, Hu Y, Chen Z, et al. Conesep: Cone-based robust noise-unlearning compositional network for composed image retrieval[J]. arXiv preprint arXiv:2604.20358, 2026.

### justification

This paper proposes a technically sound approach with clear mathematical formulas, achieving significant empirical improvements on a subset of target multi-intents. Each component is validated through comprehensive ablation experiments, and the argument is rigorously structured. The core idea of combining isolated intent and contextual intent effects is reasonable, while list ordering extension naturally addresses the hierarchical relevance problem. These advantages elevate it above the minimum acceptable rejection criteria. However, the lack of crucial baseline comparisons—particularly CIR-LVLM (Sun et al., 2025) directly targeting intent-aware encoding and ConeSep representing a strong recent alternative—makes it impossible to determine whether CLEAR's improvements are truly superior to existing techniques. Furthermore, the current experiments lack efficiency experiments and case studies.

### feedback

1.	Regarding the missing baseline comparisons: Could the authors explain why CIR-LVLM [1] or related work is not included in Tables 1-2? Similarly, ConeSep [2] is directly related to intent modeling and decoupling, could the authors explain why they were excluded (e.g., they use incompatible backbones or are training-free paradigms not comparable under supervised settings)?
2.	Could the author analyze the failure modes of LLM-based intent extraction? Specifically: (a) How many queries have ambiguous intent extractions or parsing errors? (b) Have you tried adding noise to modifacation text (e.g., randomly discarding or swapping intents) to test the robustness of CLEAR to imperfect decomposition? Are there any solutions and case studies for LLM illusion scenarios?
3.	As mentioned in question 2 of the weakness section, it would be helpful if the author could add some efficiency experiments and case study comparisons, which wouldn't take much time.

If the author can provide results to illustrate the problems mentioned above, my evaluation score can be increased by 1 point.

[1] Sun Z, Jing D, Yang G, et al. Leveraging large vision-language model as user intent-aware encoder for composed image retrieval[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2025, 39(7): 7149-7157.
[2] Li Z, Hu Y, Chen Z, et al. Conesep: Cone-based robust noise-unlearning compositional network for composed image retrieval[J]. arXiv preprint arXiv:2604.20358, 2026.

### rating

5

### confidence

5


---

## 四、AI 评审（AI Review）

- 签名：AI Reviewer（AAAI.org/2027/Conference/AI_Reviewer）
- Note ID：2EqqSVQnU2
- 提交时间：2026-09-02 01:47:52 UTC
- 修改时间：2026-09-24 21:21:11 UTC

### title

AI Review

### review

**Title:** CLEAR: Intent Consistency Learning with Intent-Graded Listwise Ranking for Multi-Intent Composed Image Retrieval

**Synopsis of the paper**  
CLEAR addresses composed image retrieval when modification text contains multiple editing intents. It aligns each intent’s isolated effect with its contribution inside the complete query and regularizes different intent effects toward orthogonality. It also mines candidate groups using full, partial, and reference-only queries, then applies listwise supervision over the resulting hierarchy. Experiments cover FashionIQ and CIRR.

**Summary of Review**  
The paper presents a concrete leave-one-intent-out representation objective and broad improvements on FashionIQ. However, the paper’s own example contradicts the central interpretation of its ranking hierarchy: two candidates satisfying all displayed intents are nevertheless assigned different relevance levels, while the evaluation measures only exact-target recall. The consistency objective also assumes that intents remain meaningful and approximately independent in isolation, although the paper’s example contains dependent edits. Finally, directly overlapping work narrows the task novelty and leaves an important cited baseline unevaluated.

**Strengths**

- The selected problem covers a substantial rather than exceptional part of FashionIQ. Figure 1 reports that multi-intent queries constitute 88.4 percent of the training split and 90.0 percent of validation, while both examined baselines decline from single- to multi-intent queries; this supports the practical relevance of studying this regime.

- The leave-one-intent-out construction provides a concrete operational definition of contextual interference. Equations (6)–(10) compare an intent’s marginal contribution within the complete query with its isolated edit direction, making the proposed consistency idea directly optimizable.

- The FashionIQ evidence is broad rather than dependent on one category or retrieval depth. Table 1 shows improvements over the strongest listed baseline across every category-level metric and raises aggregate AVG from 65.73 to 67.20.

- The ablation design distinguishes additions to a common Base from removals from the full system. Table 3 shows that ranking supplies the largest increment, while consistency and orthogonality have smaller complementary effects.

**Weaknesses**

- The paper’s own example contradicts the claim that Equation (15) orders candidates by degree of intent satisfaction. In Figure 2, both the target and the candidate labeled “False Negative” have check marks for “Puppy,” “Running,” and “No person,” yet the displayed ground truth strictly orders the target above that candidate; Section 3.4 likewise says $N\_i^H$ may contain false negatives while imposing $I\_i^t \succ N\_i^H$. Because Tables 1–3 measure only retrieval of the paired target, they do not establish that this strict hierarchy reflects graded relevance rather than annotation identity.

- Intent Consistency Learning assumes that each edit remains meaningful and should have a similar effect in isolation. Figure 2’s instruction “make the dogs run together” depends on first adding another dog to a reference containing one dog, yet Equation (7) aligns its isolated and contextual directions and Equation (12) discourages overlap between related edit directions. For dependent or referential intents, these objectives can penalize valid compositional interactions.

- The claim that prior studies generally do not formulate multi-intent CIR as a distinct setting omits directly overlapping work. TEMA explicitly studies multi-modification CIR and introduces multi-modification FashionIQ and CIRR variants (Li et al., 2026), but neither its title nor citation appears in the manuscript. This prior work substantially narrows the novelty of the task formulation, although CLEAR’s consistency and ranking objectives remain technically distinct.

- A closely related cited method is absent from the empirical comparison. Section 2 cites ConText-CIR under “concept–region alignment,” but Tables 1–2 do not compare against it even though its Text Concept-Consistency loss and CIRR evaluation directly bear on the representation-side contribution (Xing et al., 2025). Without that comparison, the empirical advantage over the closest cited consistency-based alternative is unresolved.

- Figure 4 does not attribute the larger multi-intent margin to CLEAR’s proposed mechanisms. It compares complete systems with differing encoder families and pretraining, while Table 3 does not stratify Base, IC, Orth, and Rank by intent count. The reported 2.47-point multi-intent margin therefore cannot distinguish the proposed objectives from other full-system differences.

- Several CIRR headline margins are too small to interpret without run-to-run uncertainty. In Table 2, CLEAR exceeds the strongest listed baseline by 0.19 at R@1, 0.21 at R@10, 0.01 at subset R@3, and 0.23 AVG, while R@50 and subset R@3 each span less than one point across all methods; no repeated seeds, intervals, or significance tests are reported. These results establish the reported ordering but not its stability.

**Suggestions for Improvement**

- A single running example should accompany Equations (4)–(15), showing the original modification, extracted atomic intents, leave-one-out queries, weakened single-intent expression, and resulting candidate groups. This would make the semantic transformations inspectable without reconstructing them across several subsections.

- The repeated challenge–solution discussion in the abstract, Figure 2 explanation, introduction, and contribution list could be consolidated into a concise assumptions-and-contributions table. The recovered space could introduce the intent-extraction process before Figure 1 relies on its labels.

- A computational-cost analysis would clarify scalability. Section 3.4 refreshes a global image feature bank and performs three retrieval operations per query at every epoch, but Section 4 does not report mining time, memory use, or overhead relative to Base.

**Additional Details and Minor Issues**

- Equations (1) and (3) do not state whether query and candidate embeddings are normalized, which affects interpretation of the learnable similarity scale.

- The main text gives neither values nor location pointers for $\epsilon$, $T\_g$, mining TopK, the intent-extraction model, or prompt constraints.

- Figure 1 shows a slight recovery from two intents to three-or-more intents, supporting a single-versus-multiple drop rather than monotonic degradation with intent count.

- At the adopted FashionIQ weights, Figure 5 reports 67.06 and 67.11 in the two sweeps, whereas Table 3 implies 67.21; the differing run or protocol should be identified.

- Equation (17) avoids tuned group weights but still fixes unit-spaced group scores, so the corresponding claim should be qualified.

**References**

Li, Z., Hu, Y., Fu, Z., Chen, Z., Li, Y., & Nie, L. (2026). TEMA: Anchor the image, follow the text for multi-modification composed image retrieval. In *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics, Volume 1: Long Papers* (pp. 24421–24442). Association for Computational Linguistics. ([aclanthology.org](https://aclanthology.org/2026.acl-long.1121/))

Xing, E., Kolouju, P., Pless, R., Stylianou, A., & Jacobs, N. (2025). ConText-CIR: Learning from concepts in text for composed image retrieval. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 19638–19648). ([openaccess.thecvf.com](https://openaccess.thecvf.com/content/CVPR2025/html/Xing_ConText-CIR_Learning_from_Concepts_in_Text_for_Composed_Image_Retrieval_CVPR_2025_paper.html))
