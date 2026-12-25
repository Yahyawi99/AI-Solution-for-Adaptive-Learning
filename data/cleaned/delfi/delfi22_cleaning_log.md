| step | rule | method | rows_affected | before_value | after_value |
| --- | --- | --- | --- | --- | --- |
| 1. Profile | Triage scroll.csv | exclude_from_quiz_mvp | 0 | scroll.csv | excluded |
| 1. Profile | Triage user_acceptances.csv | exclude_from_quiz_mvp | 0 | user_acceptances.csv | excluded |
| 1. Profile | Triage m_assign.csv | exclude_from_quiz_mvp | 0 | m_assign.csv | excluded |
| 1. Profile | Triage m_assign_grades.csv | exclude_from_quiz_mvp | 0 | m_assign_grades.csv | excluded |
| 1. Profile | Initial audit of 5 core Moodle tables | summary_scan | 14079 | {'m_quiz_attempts': (13335, 15), 'm_quiz': (158, 41), 'm_course_modules': (522, 21), 'm_course_sections': (48, 10), 'no_students': (16, 2)} | profiled |
| 2. Standardize | no_students column names | strip+lower | 16 | ['Unnamed: 0', 'Unnamed: 1'] | ['unnamed: 0', 'unnamed: 1'] |
| 2. Standardize | m_quiz_attempts.timefinish == 0 | 0->NA | 2395 | 0 | NA |
| 2. Standardize | m_course_sections text & HTML | unescape+strip_html+collapse_ws | 48 | raw HTML/whitespace | clean text |
| 3. Deduplicate | m_quiz_attempts exact duplicates | drop_duplicates(all cols) | 0 | 13335 | 13335 |
| 3. Deduplicate | m_quiz exact duplicates | drop_duplicates(all cols) | 0 | 158 | 158 |
| 3. Deduplicate | m_course_modules exact duplicates | drop_duplicates(all cols) | 0 | 522 | 522 |
| 3. Deduplicate | m_course_sections exact duplicates | drop_duplicates(all cols) | 0 | 48 | 48 |
| 3. Deduplicate | no_students exact duplicates | drop_duplicates(all cols) | 0 | 16 | 16 |
| 3. Deduplicate | m_quiz_attempts duplicate (userid, quiz, attempt) | keep_latest | 0 | 13335 | 13335 |
| 3. Deduplicate | Fuzzy m_quiz.name audit | SequenceMatcher>=0.88 (flag only) | 0 | 0 unique names | 0 pairs |
| 4. Missing | Non-student accounts in m_quiz_attempts | anti_join(no_students) | 357 | 13335 | 12978 |
| 4. Missing | Unfinished quiz attempts | filter(state=='finished') | 2107 | 12978 | 10871 |
| 4. Missing | Missing required fields ['userid', 'quiz', 'sumgrades', 'timestart', 'timefinish'] | drop_na | 92 | 10871 | 10779 |
| 4. Missing | m_course_sections both name & summary empty | flag(text_missing_flag) | 48 | 48 empty | 48 flagged |
| 5. Outliers | m_quiz.sumgrades <= 0 or NaN | drop_rows | 11 | 158 | 147 |
| 5. Outliers | Extreme quiz duration_s > 2h | cap(7200.0s) | 503 | 36371283s | 7200s |
| 6. Select Columns | Drop zero-variance Moodle visibility/availability columns | drop_zero_variance | 10604 | visible=100% 1, availability_gates=0% | dropped 4 cols; kept 12 |
| 6. Select Columns | Join Moodle tables & keep native KT + structural fallback fields | denormalize+column_projection | 10604 | attempts=10779 | shape=(10604, 12) |
