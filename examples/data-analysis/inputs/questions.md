# Questions about the Palmer penguins data (penguins.csv)

Missing values are written `NA`. For each question, use every row that has the values the
question needs (do not drop rows for missing values in other columns).

1. How many penguins are in the data, and how many have no missing values in any column?
   Keys: `n_rows`, `n_complete`.
2. What is the mean body mass, in grams, of each species?
   Key: `body_mass_mean_by_species` (an object keyed by species name).
3. What is the Pearson correlation between flipper length and body mass, over all penguins and
   within each species?
   Keys: `flipper_mass_r_all`, `flipper_mass_r_by_species`.
4. Within each species, how much heavier are males than females on average (mean male body mass
   minus mean female body mass, in grams; rows without a recorded sex are left out)?
   Key: `male_minus_female_mass_by_species`.
5. What is the Pearson correlation between bill length and bill depth over all penguins, and within
   each species? Does pooling the species change the picture?
   Keys: `bill_r_all`, `bill_r_by_species`.

Save the answers to `results.json` with exactly these keys (numbers unrounded), and save one figure,
`figure.png`, that shows bill length against bill depth coloured by species.
