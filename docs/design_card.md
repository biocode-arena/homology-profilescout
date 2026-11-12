# Design card: profilescout (homology)

> Algorithmic similarity and reference-relative distinctiveness only. Scores depend on the ontology version and the named reference library; they are not percentages, not evidence of code copying or of access to source code, and an unexplained component is not evidence of novelty. draft ontology, not reviewed by a domain expert

## Resemblance (method level)

| Reference | S at method level | Share of components explained alone |
|---|---|---|
| mmseqs-gpu | 0.432 | 0.381 |
| diamond-ultra | 0.443 | 0.452 |
| mmseqs | 0.445 | 0.452 |
| mmseqs-s75 | 0.512 | 0.524 |
| last | 0.253 | 0.190 |
| diamond-fast | 0.398 | 0.381 |
| blastp | 0.323 | 0.333 |

mmseqs-s75 explains the largest share of this tool's components alone (0.524).

## Outside the library

RUS is 0.262: the slot-weighted share of this tool's components whose method no reference tool uses.

Counting the 8 unmapped items as explained gives RUS 0.188; counting them as unexplained gives 0.492.

The reference tools score 0.000 to 0.312 against each other; this tool is within that range. Leave-one-out RUS of each reference, scored against the other references: mmseqs-gpu 0.083, diamond-ultra 0.000, mmseqs 0.000, mmseqs-s75 0.000, last 0.250, diamond-fast 0.000, blastp 0.312. Each reference is scored against the other 6 references and this tool against all 7, so the two numbers are not on equal terms.

By prior-art tier: published_in_field 0.262, related_in_field 0.000, textbook 0.000, none_recorded 0.000. The tier none_recorded means that the prior-art file records no earlier use; it is not evidence that none exists.

Components that no reference tool explains:

| Slot | Concept | Prior-art tier | Basis | Evidence |
|---|---|---|---|---|
| seeding | `seeding/exact_words/contiguous_exact_word/unlisted` | published_in_field | RAPSearch2 matches exact 6-mers of a reduced alphabet, BLAT requires matches of its k-mer index (abstract), MMseqs2 can switch off similar k-mers with --exact-kmer-matching, and Edgar counted exact k-mers of compressed alphabets (abstract). | src/main.cpp:656-656; src/main.cpp:658-658 |
| scoring_system | `scoring_system/profile_scoring/position_specific_score_matrix/iterated_alignment_pssm` | published_in_field | PSI-BLAST combines significant alignments into a position-specific score matrix (abstract), Gribskov et al. introduced profile analysis (abstract), MMseqs2 and MMseqs2-GPU build and align with profiles, and CS-BLAST derives context-specific profiles from a window around each query residue (abstract). | src/main.cpp:948-948; src/main.cpp:581-581; src/main.cpp:589-589; src/main.cpp:642-642; src/main.cpp:643-643; src/main.cpp:648-648; src/main.cpp:280-280 |
| search_strategy | `search_strategy/pass_structure/iterative_profile_search/unlisted` | published_in_field | PSI-BLAST, JackHMMER and HHblits iterate profile searches (abstracts), MMseqs2 iterates with profiles built from earlier results (full text), and a review covers profile-profile methods (abstract). | src/main.cpp:1395-1395; src/main.cpp:1463-1463; src/main.cpp:1524-1524; src/main.cpp:1525-1525; src/main.cpp:857-857; src/main.cpp:946-946; src/main.cpp:948-948; src/main.cpp:959-959 |

## Not measured

Design choices with no ontology term. They are in neither the numerator nor the denominator of RUS:

| Slot | Description | Reason |
|---|---|---|
| seeding | In the large-database second retrieval pass, seed words come from selected homologs mapped to query coordinates and two sequences formed from the highest and second-highest scoring profile residues. | No family/method fits this word-source expansion: neighbourhood_words requires query-word expansion by a score criterion or bounded substitutions, neither of which is evidenced here. The exact word shapes and iterative pass structure are already mapped; this entry records only the additional seed-source choice. |
| prefilter | A gapped preliminary score without target composition correction bypasses full corrected scoring for weak candidates, returning a penalized estimate instead. | No family/method fits a gapped-to-gapped correction gate. staged_profile_filter requires ungapped then gapped stages against every entry; the large-database seed filtering is not such an exhaustive profile cascade, and the small-database branch starts with gapped DP. Only the gating and changed score are at issue here, not the excluded precision or SIMD implementation. |
| prefilter | The large-database branch combines the best ungapped score with discounted support from a second nearby distinct diagonal and applies a target-length adjustment before candidate admission. | No family/method fits this two-diagonal score combination. It neither requires two hits on the same diagonal nor chains segments by DP; diagonal_region_scoring additionally requires consistent non-overlapping runs leading to banded alignment, which the extraction does not describe. This is distinct from the mapped X-drop extension that supplies its scores. |
| prefilter | Candidates that exactly reverse the query or a selected homolog are suppressed from scoring and profile refinement by a sentinel score. | No family/method fits an internal exact-reversal candidate rejection rule; it is neither local-complexity masking nor a diagonal criterion, alignment-score filter, or ranked candidate cutoff. |
| scoring_system | Scores from successive profile rounds are blended with earlier scores rather than replacing them outright. | No family/method fits combination of whole-alignment scores across rounds; position_specific_score_matrix describes residue scores, not this additional hit-ranking operation. |
| scoring_system | Comparisons to selected representative homologs supply a weighted support bonus based on the two largest and mean score excesses, excluding self comparisons and equal-composition pairs. | No family/method fits this multi-homolog support score. It is neither a profile-column score nor a learned pair prediction; the equal-composition exclusion is a gate within the bonus, not pairwise_matrix_adjustment. The representatives are selected during the search rather than from a preclustered database. |
| scoring_system | Candidates that contributed to a profile receive separate rank and significance-score caps derived from their score at first profile admission and representative support. | No family/method fits history-dependent caps on whole-hit ranking and significance scores. These modify scores used for hit selection rather than only formatting output, and are distinct from residue-level profile construction. Numeric cap settings are not separate items. |
| statistics | Fixed lambda and K constants transform matrix and profile alignment scores with query and target length normalization, and adjusted scores enter an exponential database-size-dependent E-value expression. | No family/method fits the evidenced parameter source literally. tabulated_gapped_parameters requires stored tables fitted beforehand for named matrix/gap pairs; the extraction establishes fixed constants but not such tables or provenance. No runtime computation, empirical fitting, or trained prediction is described. Length normalization does not subtract expected alignment length, so effective_length_correction does not fit; explicit E-values also rule out score_threshold_without_significance. |

Slots in which the mapping found no component: statistics.

This card does not measure the effect of any component on benchmark results.

## Provenance

- Extractor: gpt-6-astra, prompt version extraction_v2, 450 anchors checked against the source.
- Mapper: gpt-6-astra, prompt version mapping_v2.
- Ontology: ontology_v1.yaml, version 1, sha256 ab7e79d3de0d.
- Reference library: homology_sota_v1 (mmseqs-gpu, diamond-ultra, mmseqs, mmseqs-s75, last, diamond-fast, blastp).
- Prior-art file: prior_art_v1.yaml, version 1, status draft.
