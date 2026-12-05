# exp22 (English) — one paragraph changed as asked

W whole · P patch, OLD exact · F the same patches, OLD found by letters · N2 rewritten keeping the sentence numbers. done = the task's own check; ok = done + the untouched sentences kept word for word (+ no text around W).

| model | W ok | W done | P ok | F applied | F ok | N2 applied | N2 ok | N2 done | s |
|---|---|---|---|---|---|---|---|---|---|
| gemma3_1b | 5/13 | 9/13 | 2/13 | 12/13 | 3/13 | 11/13 | 5/13 | 7/13 | 216 |
| qwen3_1_7b | 7/13 | 9/13 | 5/13 | 13/13 | 5/13 | 13/13 | 3/13 | 3/13 | 401 |
| qwen3_5_2b | 8/13 | 10/13 | 9/13 | 13/13 | 10/13 | 11/13 | 4/13 | 5/13 | 697 |

## gemma3_1b

- 1. After the sentence about Hamlet, add a new sentence: it wa — W:✗kept 0.00 P:✗kept 0.83 F:✗kept 0.83 N:✗no sentence 7
- 2. Remove the mention of the Macbeth films, but keep Romeo an — W:✗kept 0.20 P:✗not done F:✗not done N:✗kept 0.80 (N2 changed: [4])
- 3. Correct it: Shakespeare wrote not 37 but 38 plays. — W:✗kept 0.00 P:✗OLD not found: Shakespeare wrote not 37 but 38 plays. F:✓ N:✓ (N2 changed: [1])
- 4. Shorten the paragraph to three sentences, keep Hamlet. — W:✓ P:✗not done F:✗not done N:✓ (N2 changed: [2, 3])
- 5. Make the last sentence simpler, for schoolchildren. — W:✗kept 0.00 P:✗OLD not found: Shakespeare’s language seems difficult, so schools F:✗kept 0.80 N:✗kept 0.80 (N2 changed: [4, '+'])
- 6. Fix the typos. — W:✓ P:✗not done F:✗not done N:✓ (N2 changed: [1, 2])
- 7. Replace the word "pigments" with "colorants" everywhere. — W:✗kept 0.00 P:✗OLD not found: Chlorophyll absorbs red and blue light and reflect F:✗kept 0.00 N:✗kept 0.00 (N2 changed: [1, 2, 3, 4])
- 8. Add at the very beginning the sentence: "Why do leaves tur — W:✗kept 0.50 P:✗kept 0.75 F:✗kept 0.75 N:✗kept 0.50 (N2 changed: [1, 2])
- 9. Turn the paragraph into a list of four items. — W:✓ P:✗OLD not found: In autumn chlorophyll breaks down, and the yellow  F:✗not done N:✗not done (N2 changed: [1, 2])
- 10. Move the deadline from 15 to 17 October. — W:✓ P:✓ F:✓ N:✓ (N2 changed: [1])
- 11. Remove the thanks at the end. — W:✓ P:✗OLD not found: “Thank you for your quick work last quarter.” F:✗not done N:✗not done (N2 changed: [])
- 12. Add that questions can be phoned to Olena Kravchuk: 044 12 — W:✗kept 0.25 P:✗OLD not found: exact fragment 1 of the paragraph F:✗OLD not found: exact fragment 1 of the paragraph N:✗no sentence 5
- 13. Make the letter less formal, friendly. — W:✗not done P:✓ F:✓ N:✓ (N2 changed: [1, 2, 3, 4])

## qwen3_1_7b

- 1. After the sentence about Hamlet, add a new sentence: it wa — W:✓ P:✗not done F:✗not done N:✓ (N2 changed: ['+'])
- 2. Remove the mention of the Macbeth films, but keep Romeo an — W:✓ P:✓ F:✓ N:✗not done (N2 changed: ['+'])
- 3. Correct it: Shakespeare wrote not 37 but 38 plays. — W:✗not done P:✓ F:✓ N:✗not done (N2 changed: [1])
- 4. Shorten the paragraph to three sentences, keep Hamlet. — W:✓ P:✗not done F:✗not done N:✗not done (N2 changed: [2, '+'])
- 5. Make the last sentence simpler, for schoolchildren. — W:✗kept 0.00 P:✗kept 0.00 F:✗kept 0.00 N:✗not done (N2 changed: ['+'])
- 6. Fix the typos. — W:✓ P:✓ F:✓ N:✓ (N2 changed: [1, 2])
- 7. Replace the word "pigments" with "colorants" everywhere. — W:✗kept 0.50 P:✗OLD not found: Chlorophyll absorbs red and blue light and reflect F:✗kept 0.50 N:✗kept 0.50 (N2 changed: [1, 2, 3, '+'])
- 8. Add at the very beginning the sentence: "Why do leaves tur — W:✗kept 0.50 P:✗OLD not found: Chlorophyll absorbs red and blue light and reflect F:✗kept 0.50 N:✗kept 0.50 (N2 changed: [1, 2, '+', 1, 2])
- 9. Turn the paragraph into a list of four items. — W:✗not done P:✗OLD not found: Chlorophyll absorbs red and blue light and reflect F:✗not done N:✗not done (N2 changed: [1, 2, '+'])
- 10. Move the deadline from 15 to 17 October. — W:✓ P:✓ F:✓ N:✗not done (N2 changed: ['+'])
- 11. Remove the thanks at the end. — W:✗not done P:✗not done F:✗not done N:✗not done (N2 changed: ['+'])
- 12. Add that questions can be phoned to Olena Kravchuk: 044 12 — W:✓ P:✓ F:✓ N:✓ (N2 changed: ['+'])
- 13. Make the letter less formal, friendly. — W:✓ P:✗not done F:✗not done N:✗not done (N2 changed: [2, 3, 4, '+'])

## qwen3_5_2b

- 1. After the sentence about Hamlet, add a new sentence: it wa — W:✓ P:✓ F:✓ N:✗not done (N2 changed: [2])
- 2. Remove the mention of the Macbeth films, but keep Romeo an — W:✗not done P:✓ F:✓ N:✓ (N2 changed: [3])
- 3. Correct it: Shakespeare wrote not 37 but 38 plays. — W:✓ P:✓ F:✓ N:✗not done (N2 changed: [1, 6])
- 4. Shorten the paragraph to three sentences, keep Hamlet. — W:✓ P:✓ F:✓ N:✓ (N2 changed: [])
- 5. Make the last sentence simpler, for schoolchildren. — W:✗not done P:✓ F:✓ N:✗not done (N2 changed: [6])
- 6. Fix the typos. — W:✓ P:✓ F:✓ N:✗not done (N2 changed: [4])
- 7. Replace the word "pigments" with "colorants" everywhere. — W:✗kept 0.50 P:✗OLD not found: Chlorophyll absorbs red and blue light and reflect F:✓ N:✗kept 0.50 (N2 changed: [2, 3, 4])
- 8. Add at the very beginning the sentence: "Why do leaves tur — W:✗kept 0.50 P:✓ F:✓ N:✗bad line: Why do leaves turn yellow in autumn?
- 9. Turn the paragraph into a list of four items. — W:✗not done P:✗not done F:✗not done N:✗not done (N2 changed: [4])
- 10. Move the deadline from 15 to 17 October. — W:✓ P:✗kept 0.33 F:✗kept 0.33 N:✓ (N2 changed: [1])
- 11. Remove the thanks at the end. — W:✓ P:✓ F:✓ N:✗not done (N2 changed: [4])
- 12. Add that questions can be phoned to Olena Kravchuk: 044 12 — W:✓ P:✓ F:✓ N:✗no sentence 5
- 13. Make the letter less formal, friendly. — W:✓ P:✗not done F:✗not done N:✓ (N2 changed: [1, 3, 4])
