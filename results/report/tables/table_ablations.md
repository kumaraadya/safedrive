| Variant                                       |   Mean success % |   A % |   B % |   C % |   p vs. final (exact McNemar, paired) |   Mean off-road % |   Filter time ms |   Episodes |
|:----------------------------------------------|-----------------:|------:|------:|------:|--------------------------------------:|------------------:|-----------------:|-----------:|
| Final: hold 0.5 s, recovery 1.5 s, 24 samples |             59.3 |    94 |    28 |    56 |                            nan        |              10.7 |             26.1 |        150 |
| Hold each candidate 2.0 s (proposal)          |             29.3 |    48 |    28 |    12 |                              2.15e-08 |              54.7 |             25.2 |        150 |
| Recovery 1.0 s                                |             61.3 |    98 |    32 |    54 |                              0.736    |              12.7 |             16.9 |        150 |
| Recovery 2.5 s                                |             58.7 |    92 |    30 |    54 |                              1        |              14.7 |             29.5 |        150 |
| 8 random samples                              |             62.7 |    98 |    38 |    52 |                              0.473    |               7.3 |             19.7 |        150 |
| 48 random samples                             |             58   |    96 |    22 |    56 |                              0.832    |              14.7 |             22.5 |        150 |
| Traffic predicted along its lane              |             53.3 |   100 |    30 |    30 |                              0.211    |               8.7 |             22   |        150 |
