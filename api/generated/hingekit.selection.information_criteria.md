> AIC, BIC and GCV of a fitted model on the data it was fitted to. With n samples, p parameters and the residual sum of squares SSE: AIC = n ln(SSE/n) + 2p, BIC = n ln(SSE/n) + p ln n and GCV = (SSE/n) / (1 - p/n)^2.

Source: https://complexsystemsintelligence.github.io/hingekit/api/generated/hingekit.selection.information_criteria.html

# hingekit.selection.information_criteria

hingekit.selection.information_criteria(*model*, *X*, *y*)[[source]](https://complexsystemsintelligence.github.io/hingekit/_modules/hingekit/selection.html#information_criteria)

AIC, BIC and GCV of a fitted model on the data it was fitted to.

With `n` samples, `p` parameters and the residual sum of squares `SSE`: `AIC=nln(SSE/n)+2p`, `BIC=nln(SSE/n)+plnn` and `GCV=(SSE/n)/(1-p/n)^2`. Smaller is better for all three; only differences between models fitted to the same data are meaningful.

In the book

Explained in [Chapter 3, Hinge trees](https://complexsystemsintelligence.github.io/hingekit/book/03-hinge-trees.html); also used in [Chapter 4](https://complexsystemsintelligence.github.io/hingekit/book/04-sums-maxima-and-shared-hinges.html). Worked examples with parameter studies: [Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html#sphx-glr-auto-examples-book-ch03-trees-py), [A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html#sphx-glr-auto-examples-book-ch04-sums-py). All parameters are tabulated in Appendix D, *Parameter reference*, of the [PDF](https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf).

## Examples that use information_criteria

!

[How large should the model be: pruning a tree and choosing the number of hinges](https://complexsystemsintelligence.github.io/hingekit/auto_examples/11_model_size.html)

How large should the model be: pruning a tree and choosing the number of hinges

!

[Growing, reading and pruning a hinge tree](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch03_trees.html)

Growing, reading and pruning a hinge tree

!

[A sum of hinges from the first fit to the choice of its size](https://complexsystemsintelligence.github.io/hingekit/auto_examples/book/ch04_sums.html)

A sum of hinges from the first fit to the choice of its size
