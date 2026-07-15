# Training Run Log

## Run #1: 
* **Hypothesis:** Baseline run to establish initial performance.
* **What Changed:** Initial starter code, no modifications.
* **Dev bpb Before:** N/A
* **Dev bpb After:** 2.3718
* **What Concluded:** The baseline model is functional but mediocre. This score of 2.3718 bpb is the target to beat.

## Run #2: 
* **Hypothesis:** Adding a cosine LR scheduler with warmup will improve the final loss compared to a fixed learning rate.
* **What Changed:** Implemented a cosine learning rate schedule in `train.py` with default settings (`max_lr=3e-4`, `warmup_steps=200`, `min_lr=3e-5`).
* **Dev bpb Before:** 2.3718
* **Dev bpb After:** 2.6386
* **What Concluded:** The result was significantly worse. The training loss became unstable after ~1600 steps, learning rate was likely still too high in the later stages of training, preventing convergence. The default scheduler settings were not optimal.

## Run #3:
* **Hypothesis:** A more aggressive LR schedule (higher peak, shorter warmup, lower final LR) will force faster initial learning and allow for better fine-tuning at the end, fixing the instability.
* **What Changed:** Adjusted LR scheduler parameters via command line: `--lr 4e-4 --warmup_steps 100 --min_lr 1e-5`.
* **Dev bpb Before:** 2.6386
* **Dev bpb After:** 2.3636
* **What Concluded:** Success. Better than all previous runs. This confirms the LR schedule is a key hyperparameter and that a more aggressive approach works better for this model.

## Run #4: Script-aware tokenizer (Codepoint-level)
* **Hypothesis:** Switching to a codepoint-level tokenizer will significantly improve bpb by better representing multi-byte characters (especially Hindi) and allowing the model's context window to be more effective.
* **What Changed:** Replaced `ByteTokenizer` with `CodePointTokenizer` in `tokenizer.py`. The tokenizer now builds its vocabulary from unique characters in `train_corpus.txt` with byte-level fallback. Used LR settings from Run #3 (`--lr 4e-4 --warmup_steps 100 --min_lr 1e-5`).
* **Dev bpb Before:** 2.3636
* **Dev bpb After:** 2.4012
* **What Concluded:** The bpb score slightly worsened compared to Run #3, which is unexpected. However, the training loss was still decreasing at the end of the run, suggesting the model might not have fully converged or the current LR settings are not optimal for this new tokenizer. The codepoint tokenizer itself is a more efficient representation, but its interaction with the current model/LR needs further investigation.

## Run #4.1: Aggressive LR with Codepoint Tokenizer
* **Hypothesis:** A much higher learning rate (`1e-3`) will allow the model to converge faster and reach a better result with the more efficient codepoint tokenizer.
* **What Changed:** Kept the `CodePointTokenizer` from Run #4. Increased learning rate schedule parameters significantly via command line: `--lr 1e-3 --warmup_steps 100 --min_lr 1e-4`.
* **Dev bpb Before:** 2.4012
* **Dev bpb After:** 2.1617
* **What Concluded:** Huge success. This is the best score so far. The aggressive learning rate paired with the codepoint tokenizer was highly effective, confirming that a better token representation allows for much faster learning.

## Run #5.1: Trained BPE 
* **Hypothesis:** A trained BPE vocabulary (~4096) will outperform the codepoint tokenizer by creating more efficient sub-word tokens.
* **What Changed:** Intended to switch to a trained BPE tokenizer. However, a runtime warning showed the `bpe_tokenizer.model` file was not found, causing the system to fall back to the original `ByteTokenizer`. Kept the aggressive LR settings from Run #4.1.
* **Dev bpb Before:** 2.1617
* **Dev bpb After:** 2.2322
* **What Concluded:** The experiment failed to run with the BPE tokenizer. The result is essentially a re-run of the aggressive LR schedule with the `ByteTokenizer`. The score, while worse than the codepoint tokenizer, is a new best for the `ByteTokenizer`, confirming the power of the LR schedule. The immediate next step is to correctly run the BPE experiment.

## Run #5: Trained BPE (Abandoned)
* **Hypothesis:** A trained BPE vocabulary will outperform the codepoint tokenizer.
* **What Changed:** Switched to a BPE tokenizer with auto-training and caching.
* **Dev bpb Before:** 2.1617
* **Dev bpb After:** N/A (run abandoned)
* **What Concluded:** The BPE tokenizer training in pure Python is too slow for the time constraints of the speedrun. Abandoning this approach. The `CodePointTokenizer` from Run #4.1 is the winning tokenizer to carry forward.

## Run #6: AdamW + Gradient Clipping + GPT-2 Init
* **Hypothesis:** Bundling stabilizers (AdamW, gradient clipping, better initialization) will improve training stability and performance.
* **What Changed:** Switched to `AdamW` optimizer with `weight_decay=0.1`, added `grad-norm clip=1.0` in `train.py`. Implemented GPT-2 style weight initialization in `model.py`. Used the conservative LR settings from Run #3 (`--lr 4e-4`) as per the plan.
* **Dev bpb Before:** 2.1617
* **Dev bpb After:** 2.4427
* **What Concluded:** The score worsened significantly. This is attributed to using the conservative LR schedule from Run #3. Run #4.1 proved that a much more aggressive LR is needed for the codepoint tokenizer. This run confirms the stabilizers cannot compensate for a suboptimal LR. The next logical step is to combine the stabilizers with the high-performance LR from Run #4.1.

## Run #6.1: Stabilizers with Ultra-Aggressive LR
* **Hypothesis:** Pushing the learning rate even higher (`4e-3`), supported by the new stabilizers, might accelerate convergence and find a better minimum.
* **What Changed:** Kept the stabilizers from Run #6 (AdamW, clipping, init). Increased learning rate to `--lr 4e-3`.
* **Dev bpb Before:** 2.4427
* **Dev bpb After:** 2.3091
* **What Concluded:** The result is better than the under-tuned Run #6, but significantly worse than our best score from Run #4.1 (2.1617). This indicates that a learning rate of `4e-3` is too aggressive and hurts performance, even with stabilizers. The optimal learning rate seems to be lower.

## Run #6.2: Stabilizers with Optimal LR
* **Hypothesis:** The stabilizers (AdamW, clipping, init) will improve performance when paired with the proven optimal learning rate from Run #4.1 (`1e-3`).
* **What Changed:** Kept the stabilizers from Run #6. Used the aggressive LR from Run #4.1: `--lr 1e-3`.
* **Dev bpb Before:** 2.3091
* **Dev bpb After:** 2.2563
* **What Concluded:** The score is still significantly worse than the 2.1617 achieved without stabilizers. This strongly suggests that the stabilizer configuration, particularly the `weight_decay=0.1`, is too restrictive for this model and tokenizer combination when using a high learning rate. We will proceed without these stabilizer changes.

## Run #7: Embedding Factorization + Weight Tying
* **Hypothesis:** Tying input/output embeddings and reinvesting the freed parameter budget into model width (`n_embd=192`) will improve performance.
* **What Changed:** In `model.py`, set `tie_weights=True` and `n_embd=192`. Reverted stabilizer changes from Run #6.x. Used best LR settings (`--lr 1e-3`).
* **Dev bpb Before:** 2.1617
* **Dev bpb After:** 2.1875
* **What Concluded:** The score slightly worsened compared to our best run. While making the model wider and more parameter-efficient is a sound architectural idea, it did not yield an immediate improvement. We will keep this architecture for the next run to test the sequence curriculum.

## Run #8: Sequence-Length Curriculum
* **Hypothesis:** Ramping sequence length from 32 to 128 over the first ~35% of steps will improve performance by allowing for faster, more efficient updates early in training.
* **What Changed:** Implemented a block size ramp in `train.py` (from 32 to 128 over 700 steps). Kept the wider model architecture from Run #7.
* **Dev bpb Before:** 2.1875
* **Dev bpb After:** 2.1850
* **What Concluded:** The curriculum provided a marginal improvement over the fixed-length training on the same model. This confirms the technique is beneficial, but it was not enough to overcome the performance deficit of the wider model compared to the narrower one from Run #4.1.

## Run #8.1: Faster Sequence-Length Curriculum
* **Hypothesis:** A faster ramp-up to the full sequence length (400 steps vs 700) will be more effective.
* **What Changed:** Changed `--block_size_ramp_steps` to 400. Kept the wider model architecture.
* **Dev bpb Before:** 2.1850
* **Dev bpb After:** 2.1812
* **What Concluded:** Another marginal improvement. The faster ramp is slightly better. However, the results from Runs #7 and #8 strongly suggest that the wider model (`n_embd=192`) is fundamentally worse than the narrower model from Run #4.1, even with these training improvements.

## Run #8.2: Narrower Model with Sequence-Length Curriculum
* **Hypothesis:** Combining the best-performing narrow model architecture (`n_embd=160`, `tie_weights=False`) with the proven sequence-length curriculum will finally break our bpb record of 2.1617.
* **What Changed:** Reverted `n_embd` to 160 and `tie_weights` to `False` in `model.py`. Kept LR and curriculum settings from Run #8.1 (`--block_size_ramp_steps 400`).
* **Dev bpb Before:** 2.1812
* **Dev bpb After:** 2.1750
* **What Concluded:** The score improved slightly over the previous curriculum runs, confirming the narrower model is indeed better. However, it still did not beat our overall best score from Run #4.1 (2.1617). This suggests that while the curriculum is beneficial, its impact might be limited or it needs further tuning.

## Run #8.3: Narrower Model with Weight Tying
* **Hypothesis:** Adding `tie_weights=True` to the best-performing narrow model (`n_embd=160`) will act as a useful regularizer and improve performance.
* **What Changed:** Set `tie_weights=True` in `model.py`, keeping `n_embd=160`. Kept curriculum and LR settings.
* **Dev bpb Before:** 2.1750
* **Dev bpb After:** 2.1790
* **What Concluded:** The score slightly worsened. This confirms that for this architecture and training setup, not tying weights is superior. We will revert this change and proceed with `tie_weights=False` as our best configuration.

## Run #9: Add Dropout
* **Hypothesis:** Adding dropout (`0.2`) will act as a regularizer and improve generalization, leading to a better score.
* **What Changed:** Set `dropout=0.2` in `model.py`. Kept the best architecture (`n_embd=160`, `tie_weights=False`) and training settings.
* **Dev bpb Before:** 2.1790
* **Dev bpb After:** 2.4374
* **What Concluded:** The score worsened dramatically. A dropout rate of 0.2 is too aggressive for this model and training budget, preventing it from learning effectively. We will revert this change.

## Run #9.1: Deeper Model
* **Hypothesis:** Increasing the model depth (`n_layer=5`) to use the available parameter budget will improve performance.
* **What Changed:** Set `n_layer=5` and reverted `dropout=0.0` in `model.py`. Kept all other best settings.
* **Dev bpb Before:** 2.4374
* **Dev bpb After:** 2.1887
* **What Concluded:** The score is still worse than our best of 2.1617. This indicates that for our 2000-step training budget, a deeper model is not as effective as the original 4-layer architecture. The added complexity may require more training time to be beneficial.

## Run #10: SwiGLU Activation
* **Hypothesis:** Replacing the standard GELU activation in the MLP block with a more modern SwiGLU activation will improve model performance.
* **What Changed:** Reverted to the best-performing architecture (`n_layer=4`, `n_embd=160`). Replaced the MLP block in `model.py` with a SwiGLU implementation, adjusting the hidden dimension to keep parameter count similar.
* **Dev bpb Before:** 2.1887
* **Dev bpb After:** 2.1016
* **What Concluded:** **Major Success!** This is our new best score by a significant margin. This architectural change proved to be highly effective, suggesting the model benefits greatly from the more advanced activation function. This is our new champion configuration.
 
## Run #11: Aggressive LR with SwiGLU
* **Hypothesis:** The new, more efficient SwiGLU architecture can handle an even more aggressive learning rate, leading to faster convergence and a better score.
* **What Changed:** Kept the SwiGLU architecture from Run #10. Increased learning rate to `--lr 2e-3`, shortened warmup to 80 steps, and increased min LR to `3e-4`.
* **Dev bpb Before:** 2.1016
* **Dev bpb After:** 2.0893
* **What Concluded:** **Success!** Another new record. The hypothesis was correct. The SwiGLU architecture thrives with a more aggressive learning rate, pushing the performance boundary further. This is our new champion configuration.
