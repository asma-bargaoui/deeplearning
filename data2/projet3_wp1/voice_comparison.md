# Whisper WER par source de voix

Corpus WER = total des erreurs de mots / total des mots de référence dans chaque groupe.

| voice_source | model | quality | audio_count | word_errors | reference_words | corpus_wer |
| --- | --- | --- | --- | --- | --- | --- |
| edge | small | clean | 30 | 12 | 385 | 0.0312 |
| edge | small | degraded | 8 | 6 | 84 | 0.0714 |
| edge | small | very degraded | 2 | 5 | 25 | 0.2 |
| edge | small | all qualities | 40 | 23 | 494 | 0.0466 |
| espeak-ng | small | clean | 30 | 199 | 385 | 0.5169 |
| espeak-ng | small | degraded | 8 | 50 | 84 | 0.5952 |
| espeak-ng | small | very degraded | 2 | 22 | 25 | 0.88 |
| espeak-ng | small | all qualities | 40 | 271 | 494 | 0.5486 |
| gtts | small | clean | 30 | 19 | 385 | 0.0494 |
| gtts | small | degraded | 8 | 9 | 84 | 0.1071 |
| gtts | small | very degraded | 2 | 11 | 25 | 0.44 |
| gtts | small | all qualities | 40 | 39 | 494 | 0.0789 |
| edge | tiny | clean | 30 | 68 | 385 | 0.1766 |
| edge | tiny | degraded | 8 | 20 | 84 | 0.2381 |
| edge | tiny | very degraded | 2 | 11 | 25 | 0.44 |
| edge | tiny | all qualities | 40 | 99 | 494 | 0.2004 |
| espeak-ng | tiny | clean | 30 | 302 | 385 | 0.7844 |
| espeak-ng | tiny | degraded | 8 | 81 | 84 | 0.9643 |
| espeak-ng | tiny | very degraded | 2 | 34 | 25 | 1.36 |
| espeak-ng | tiny | all qualities | 40 | 417 | 494 | 0.8441 |
| gtts | tiny | clean | 30 | 67 | 385 | 0.174 |
| gtts | tiny | degraded | 8 | 48 | 84 | 0.5714 |
| gtts | tiny | very degraded | 2 | 25 | 25 | 1.0 |
| gtts | tiny | all qualities | 40 | 140 | 494 | 0.2834 |

Les groupes « very degraded » ne contiennent que 2 audios : à interpréter avec prudence.
