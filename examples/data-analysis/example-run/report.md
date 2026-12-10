# Palmer penguins: size, sex and bill shape

## Data overview

The data file holds 344 penguins, of which 333 have no missing value in any column. Each analysis below used every row that had the values it needed, so the number of penguins behind each result differs slightly.

## Body mass by species

Mean body mass is 3701 g for Adelie, 3733 g for Chinstrap and 5076 g for Gentoo. Adelie and Chinstrap are close in mass, while Gentoo are far heavier.

## Flipper length and body mass

Across all penguins, flipper length and body mass are strongly correlated (r = 0.87). Within each species the relationship is weaker but still positive: 0.47 for Adelie, 0.64 for Chinstrap and 0.70 for Gentoo. The stronger pooled value is consistent with differences between species adding to the relationship seen inside each one, although these results do not include flipper means to confirm this.

## Males versus females

Males are heavier than females in every species (penguins without a recorded sex were left out). The average gap is 675 g for Adelie, 412 g for Chinstrap and 805 g for Gentoo. The gap is therefore smallest in Chinstrap and largest in Gentoo.

## Bill length and bill depth

Pooling all penguins gives a weak negative correlation between bill length and bill depth (r = -0.24). Within each species, however, the correlation is clearly positive: 0.39 for Adelie, 0.65 for Chinstrap and 0.64 for Gentoo. So pooling the species does change the picture, an example of Simpson's paradox. A sign reversal like this means that differences between the species in typical bill length and depth outweigh the positive trend inside each species. The computed results here do not include per-species bill averages, so the report does not quantify which species drive the reversal; the figure lets readers see how the three groups sit relative to one another.

![Scatter plot of bill length (mm) against bill depth (mm) for Palmer penguins, coloured by species (Adelie, Chinstrap, Gentoo). Penguins missing either bill measurement are left out. Within each species the relationship is positive (r about 0.39 to 0.65), but pooling all three gives a negative correlation (r = -0.24).](figure.png)

## Takeaway

Species accounts for the largest differences in mean body mass, and the male-female gap differs by species. The bill result is a reminder that a correlation computed on mixed groups can point the opposite way from the relationship inside each group, so it is worth checking for subgroups before interpreting a pooled correlation. These results are descriptive and come from observational measurements, so they show association rather than cause.