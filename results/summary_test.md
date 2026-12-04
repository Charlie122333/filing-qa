# Results: test set

## Accuracy

| condition   |   accuracy |   correct |   n | 95% CI, questions   | 95% CI, filings   |
|:------------|-----------:|----------:|----:|:--------------------|:------------------|
| A           |      0.282 |        31 | 110 | 0.200 to 0.373      | 0.180 to 0.379    |
| B           |      0.682 |        75 | 110 | 0.591 to 0.764      | 0.579 to 0.782    |
| C           |      0.827 |        91 | 110 | 0.755 to 0.891      | 0.754 to 0.898    |

## Accuracy by question type

| question_type     |     A |     B |     C |   n |
|:------------------|------:|------:|------:|----:|
| domain-relevant   | 0.389 | 0.556 | 0.778 |  36 |
| metrics-generated | 0.135 | 0.811 | 0.946 |  37 |
| novel-generated   | 0.324 | 0.676 | 0.757 |  37 |

## Paired comparisons

| comparison   |   difference | 95% CI, filings   |   gained |   lost |   McNemar p |
|:-------------|-------------:|:------------------|---------:|-------:|------------:|
| A to B       |        0.4   | +0.282 to +0.532  |       49 |      5 |     3.9e-10 |
| B to C       |        0.145 | +0.050 to +0.240  |       19 |      3 |     0.00086 |
| A to C       |        0.545 | +0.438 to +0.663  |       62 |      2 |     2.3e-16 |

## Evidence page seen (retrieval recall)

|                   |   B, 10 pages |   C, first search |   C, all searches |
|:------------------|--------------:|------------------:|------------------:|
| all               |         0.718 |             0.8   |             0.864 |
| domain-relevant   |         0.583 |             0.722 |             0.806 |
| metrics-generated |         0.811 |             0.919 |             0.973 |
| novel-generated   |         0.757 |             0.757 |             0.811 |

## Cost, latency and refusals

| condition   |   cost per question ($) |   cost per correct answer ($) |   median seconds |   p90 seconds |   refused |
|:------------|------------------------:|------------------------------:|-----------------:|--------------:|----------:|
| A           |                 0.00032 |                       0.00113 |              2.9 |           4.5 |         5 |
| B           |                 0.00142 |                       0.00209 |              2   |           4.1 |        12 |
| C           |                 0.00198 |                       0.00239 |              4.4 |           6.7 |         2 |

## Agent behaviour (C)

|    |   mean steps |   max steps |   mean searches |   mean calculations |   forced stops |
|---:|-------------:|------------:|----------------:|--------------------:|---------------:|
|  0 |         2.31 |           6 |            1.72 |                0.17 |              2 |

## Grading method

| method   |   A |   B |   C |
|:---------|----:|----:|----:|
| judge    |  67 |  63 |  70 |
| numeric  |  38 |  36 |  38 |
| refusal  |   5 |  11 |   2 |
