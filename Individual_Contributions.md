# Individual Contributions

Here is the breakdown of the work each group member brought to our project. Since our focus was primarily on testing the grammatical capabilities of language models, the workload was largely divided by the linguistic phenomena we targeted. 

---

## 1. Shaurya
**Literature Review:** 
Read and presented on the **BLiMP Dataset** (Warstadt et al., 2020). Focused on how benchmark minimal pairs can be used to isolate linguistic phenomena and evaluate whether language models genuinely understand syntax natively.

**Tasks & Contributions:**
- **Initial Setup:** Helped set up our testing environment and the Colab notebooks we used to run all our experiments. He structured the basic logic for how to extract token probabilities and surprisal values from the language model.
- **BLiMP Evaluation:** Co-led the evaluation of the model over the BLiMP dataset. He looked at different sentence properties (like sentence length, perplexity, and probability) to help validate if the model prefers grammatical sentences over ungrammatical ones, and generated the summary charts to visualize our baseline results. 

## 2. Aadish
**Literature Review:** 
Co-read the paper on the **BLiMP Dataset** (Warstadt et al., 2020) alongside Shaurya, exploring the theoretical foundation behind using large-scale forced-choice tests for syntax.

**Tasks & Contributions:**
- **Initial Setup:** Worked with Shaurya to structure our Colab notebooks and testing workflow. He formulated our core evaluation metrics, such as calculating the probability ratios between the acceptable and unacceptable versions of our sentences.
- **BLiMP Data Pipeline:** Took charge of collecting, filtering, and organizing the subsets of the BLiMP dataset. Together with Shaurya, he analyzed the error rates and accuracies across different syntactic phenomena and compiled the findings into our summary tables.

## 3. Kshitiz
**Literature Review:** 
Studied **"Targeted Syntactic Evaluation of Language Models"** (Marvin & Linzen), which emphasizes testing whether models use hierarchical structure or just linear word order when resolving subject-verb dependencies.

**Tasks & Contributions:**
- **Subject-Verb Agreement Formulation:** Took on the massive task of hand-crafting the minimal sentence pairs for the Subject-Verb Agreement tests, breaking the category down into several nuanced sub-phenomena.
- **Testing Attractor Nouns:** Designed sentences specifically aimed at tricking the model by placing distracting plural or singular "attractor" nouns between the subject and the verb (such as inside prepositional phrases or relative clauses) to see if the model could still correctly identify the true subject.

## 4. Abhinav
**Literature Review:** 
- **Targeted Syntactic Evaluation of Language Models** (Marvin & Linzen)
- **Wh-movement** and **Grammaticality, Acceptability, and Probability** (Lau et al., 2017)

**Tasks & Contributions:**
- **Reflexive Binding:** Hand-crafted minimal pairs targeting reflexive pronouns. He designed tests to see if the model correctly binds a reflexive (like "himself" or "themselves") back to the right antecedent, even when the antecedent is separated by embedded clauses or competing nouns.
- **NPI Constraints:** Worked alongside Aviral to create and test Negative Polarity Items. He helped build the contexts to check if the language model knows that words like "ever" require a negative licensor scope (like "no students" instead of "most students") to be grammatical.

## 5. Aviral
**Literature Review:** 
- **Targeted Syntactic Evaluation of Language Models** (Marvin & Linzen)
- **Wh-movement** and **Grammaticality, Acceptability, and Probability** (Lau et al., 2017)

**Tasks & Contributions:**
- **Negative Polarity Items (NPI):** Led the evaluation and primary dataset formulation for NPIs. He designed targeted minimal pairs to verify if the model recognizes semantic licensors, focusing on the boundary constraints for grammatically sound cases versus those that violate the rule.
- **Syntactic Islands and Wh-movement:** Formulated the testing framework for filler-gap dependencies. Examined if the language model respects syntactic island constraints when trying to resolve long-distance relationships (e.g. extracting out of a complement clause vs an indirect question).
- **Reflexives Collaboration & Synthesis:** Teamed up with Abhinav on the Reflexive Binding sentences to ensure consistency in our handcrafted data. He also helped synthesize our custom testing datasets into the final probability grids and analytical tables.
