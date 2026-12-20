# Flux backup verification | 20 December 2026

[GitHub repository](https://github.com/NekoAIbot/NekoAITarderV1) is public. GitHub metadata confirmed ownership by NekoAIbot and push/admin permission. The authenticated CLI identity matched. Only local branch main existed. At intake local HEAD, remote tracking and GitHub main agreed at cebce8449cac4a09ae34023790e42f46d64796ae. No unpushed commits or tracked diffs. The missing backup was untracked work.

| Other remote branch | Verified tip | Baseline-only / branch-only commits |
|---|---|---|
| codex/add-trading-summary-report-generation | eb6ee431a92eba854ae7057ff4d802bc6134114f | 14 / 0 |
| codex/analyze-project-description | b5c1783e8af0eb5491b3563ee32ec9f95158c68b | 22 / 2 |
| codex/review-project-codebase-for-ai-models | 6f7e56b35616b914c6970c773592613e96a95ab6 | 22 / 2 |
| codex/review-project-codebase-for-ai-models-rndqbr | 7f2f3a785e9908f2cd32e72adc03f22ea9857a6e | 22 / 1 |

## Verified public snapshot

Fast-forward push adc847326345b4ebf80b3ad3efe5c77e56273577 matched GitHub main and local tree 3ea8a20185565d0c91b5fc39b418ab6af913d6db. Follow-up 20eb67622653e5297ef57414f9b931f640da1eae matched remote main and GitHub API tree e24fd0cf43fbb3cdf659f18fca352a836d2aed7b. Tree identity covers nested tracked paths and blob identities. It does not test disaster recovery from a fresh clone. This verification report and recovery summary follow that snapshot in a documentation commit. Resolve its hash with git log -1 --format=%H -- FLUX_BACKUP_VERIFICATION.md and compare against GitHub.

The snapshot includes 84 Python files, 17 Markdown files, eight JSON evidence/configuration files, one output-free notebook and ignore rules. Full path list is available via git diff --name-status cebce84 20eb676. Includes app/v2, scripts/v2, tests/v2, scratch utilities, frozen V1 configuration, charter, forensic reports, CPU assessment and inventory/transfer tools. The backup substitutes sanitized copies for two private originals. Find them under recovery/redacted. Restore the acquisition script to its original relative path only inside an isolated private working copy if required. No new market datasets, checkpoints or model binaries uploaded.

## Private exclusions and exposure

- The local FLUX_DATASET_MANIFEST.json contains absolute locations and detailed schemas, including malformed headers that encode market values. Keep it private. SHA-256 at handoff is 9edd21c4573a520cf43546f5c0d78bb52767b469b336ac2d99b4394538e0e7f5. The 922 entries cover market, model, audit and related assets. Filter backup equal to "local only" for all 353 withheld paths with reasons.
- Excluded 315 V2 Parquet files and 32 V2 JSON records including checkpoints, comparison reports, source manifests and sample-bearing eligibility spec. Also excluded the original pre-fit report, original acquire_multi_asset.py, scratch/probe_results.json, models/v1 binary, Colab ZIP and its transfer manifest. The original notebook bundle includes private material. Never upload it publicly. Excluded environment, interpreter caches and PowerShell ModuleAnalysisCache are local runtime files. Added narrow ignore rules for recovery originals and generated private data. Already tracked paths remain tracked.
- Existing public history already includes 368 market files including 119 under ignored data/raw, model artifacts and logs. Review rights, account exposure and any credential rotation privately. No history rewrite, deletions or changes of visibility. Outgoing checks included credential patterns, account references, contact and local-user paths, notebook outputs, file extensions and static Python parsing. These checks cannot certify the entire historical repository free of secrets.
- Eleven files exceed the [ordinary GitHub limit](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) of 100 MiB. See over_100_MiB in the local manifest. They include all five FX and gold complete M1 files, AUDUSD and USDJPY extension and older M1 pairs and USDCHF base raw M1. Git LFS 3.8.1 is installed. No verified free quota or distribution clearance. LFS would retain public access and may incur costs. No LFS use, storage purchase or new archive. Existing compression and direct copy avoid staging another dataset.

## Lossless private handoff

Use only an owner-controlled encrypted removable drive or encrypted private mount on an authorized machine where usage rights permit. Use a new empty directory with restricted permissions. No external destination was supplied or used. The helper verifies bytes but does not encrypt. Never choose cloud sync or a public share.

1. Verify the manifest against the SHA-256 above with Get-FileHash. Copy the manifest privately to the destination root. Use Python 3.12 and the verified flux_transfer.py from GitHub. The default scope selects seven base native gold files plus two complete native gold extensions. It checks nine files totaling 180,874,057 bytes. Use --scope market instead on both ends for all 683 market files. Do not concatenate overlapping histories.
2. From the project root, after replacing the example drive letter with the encrypted destination, run the following.

~~~powershell
.venv\Scripts\python.exe -B flux_transfer.py --copy-to E:\FluxPrivate
~~~

3. The script hashes each source, streams to exclusive new files, checks existing destinations without overwriting and re-hashes the result. On mismatch stop and investigate. Use a fresh empty destination for retry. On the receiving host verify the manifest hash independently, then run the following with its Python interpreter.

~~~powershell
python -B flux_transfer.py --root E:\FluxPrivate
~~~

4. For pre-fit parity, the nine data files alone are insufficient. On private encrypted offline media preserve the existing research/v2/colab_bundle pair, eligibility spec and referenced supporting files in their relative paths. Check each against the local inventory and verify archive SHA-256 A8316ECE480E8786647ADB10BB974EAD184E3367CF3BA4C4498C791FA2882D4B and 46 member digests. Keep account-bearing originals sealed locally or on owner-only offline backup media. Never send them to an external provider. Resolve any need for private provenance on the owner-controlled host before proceeding. Do not edit the pinned spec. The existing ZIP is a historical package, not evidence of a remote run.
5. The inventory scope verifies the whole local snapshot and disallows copying. A synthetic fixture verified exclusive creation, repeat verification and rejection of mismatched output. No external restore or training has occurred.
