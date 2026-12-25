| step | rule | method | rows_affected | before_value | after_value |
| --- | --- | --- | --- | --- | --- |
| 1. Profile | Initial data audit | summary_scan | 525534 | shape=(525534, 30) | exact_dups=0, hint_violations=0 |
| 2. Standardize | skill_name formatting | unescape+strip_html+collapse_ws | 0 | 110 unique | 110 unique |
| 2. Standardize | tutor_mode casing | strip+lower | 525534 | ['test', 'tutor'] | ['test', 'tutor'] |
| 2. Standardize | order_id dtype | to_numeric->Int64 | 0 | int64 | Int64 |
| 2. Standardize | user_id dtype | to_numeric->Int64 | 0 | int64 | Int64 |
| 2. Standardize | problem_id dtype | to_numeric->Int64 | 0 | int64 | Int64 |
| 2. Standardize | skill_id dtype | to_numeric->Int64 | 0 | float64 | Int64 |
| 2. Standardize | correct dtype | to_numeric->Int64 | 0 | int64 | Int64 |
| 2. Standardize | attempt_count dtype | to_numeric->Int64 | 0 | int64 | Int64 |
| 2. Standardize | hint_count dtype | to_numeric->Int64 | 0 | int64 | Int64 |
| 2. Standardize | hint_total dtype | to_numeric->Int64 | 0 | int64 | Int64 |
| 2. Standardize | first_action dtype | to_numeric->Int64 | 0 | int64 | Int64 |
| 2. Standardize | bottom_hint dtype | to_numeric->Int64 | 0 | float64 | Int64 |
| 2. Standardize | original dtype | to_numeric->Int64 | 0 | int64 | Int64 |
| 3. Deduplicate | Exact duplicate rows | drop_duplicates(all cols) | 0 | 525534 | 525534 |
| 3. Deduplicate | Duplicate (user, order, problem, skill) | drop_duplicates(keep='first') | 123778 | multi_skill_pairs=178674, rows=525534 | 401756 |
| 3. Deduplicate | Fuzzy skill_name check | SequenceMatcher>=0.88 (flag only) | 1 | 110 skill names | 1 candidate pairs |
| 4. Missing | Missing core IDs/target | drop_na(['order_id', 'user_id', 'correct']) | 0 | 401756 | 401756 |
| 4. Missing | Missing skill_id | drop_na(['skill_id']) | 63755 | 401756 | 338001 |
| 4. Missing | Missing skill_name text | drop_na(['skill_name']) | 12364 | 338001 | 325637 |
| 4. Missing | Missing bottom_hint with no hints used | fill_zero_when_hint_count_0_and_total_positive | 159860 | 159860 eligible NaN | 0 |
| 4. Missing | Missing bottom_hint | keep_NaN (masked later in adapter) | 119908 | 119908 NaN | 119908 kept as NaN |
| 5. Outliers | Negative ms_first_response | set_to_NaN | 6 | -7759575 | NaN |
| 5. Outliers | Extreme ms_first_response > 1h | cap(3600000.0) | 171 | 84076920.0 | 3600000.0 |
| 5. Outliers | attempt_count > 20 | cap(20) | 781 | 3824 | 20 |
| 6. Select Columns | Pass only adapter-relevant columns | column_projection | 325637 | 30 cols (dropped: 18) | 12 cols: ['order_id', 'user_id', 'problem_id', 'skill_id', 'skill_name', 'correct', 'attempt_count', 'ms_first_response', 'hint_count', 'hint_total', 'first_action', 'bottom_hint'] |
