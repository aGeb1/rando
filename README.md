# rando

The concept of rando is to provide a new way to fine-tune models with difficult
to measure metrics. The recent [RandOpt](https://github.com/sunrainyg/RandOpt)
method provided a way to fine-tune pretrained models without gradient descent or
reinforcement learning. In an attempt to take advantage of this property in a
novel way, this project prompts different candidate models to for a response to
a set of queries and then ranks the responses on some metric. This allows for
optimizing for consistent quality along all responses as opposed to quality on
an individual response, which I don't believe is possible with gradient descent.
Candidate models that do poorly are replaced with new candidates with weights
based on the other more successful candidate weights.

## Limitations

Limitations are abundant ! This diverges significantly from RandOpt, which only
undergoes one iteration, keeps the top K candidates, and has them vote on
multiple-choice problems. The method here is potentially better, potentially
worse, but as of now untested.

Testing this method will have considerable complexities. A lot of new
hyperparameters come into effect here that don't correspond closely to previous
work, requiring extensive trial-and-error to identify good values for. Ranking
responses between candidates is a non-trivial task in cases that the metric is
subjective and complex - LLM-as-a-Judge might be helpful in this case, and is
implemented here, but relying an LLM to determine a subjective measure of
quality is likely an instance of garbage-in-garbage-out.

There are also a lot of reasons to believe this method will degrade the general
capability of the model. The previous work found that as the model gets better
at a specific task it gets worse at others. By repeating the RandOpt process
multiple times to hyperfocus on a specific task without confirming general
capability inbetween, the model may get substantially worse.

The code quality as of now is very low, it is AI-generated, partially reviewed,
and entirely untested. I decided that this would be good enough for an initial
commit and hope to have significant improvements quickly.

## Citation

This project is centered around the [Neural Thickets](https://thickets.mit.edu/)
work by [Yulu Gan](https://yulugan.com/) and
[Phillip Isola](https://web.mit.edu/phillipi/). If you know how to code, or even
if you just know how to vibe code, you could probably make a better project than
mine using their research as a backbone.

## License

Copyright (c) 2026 Ari Gebhardt

Licensed under GNU Affero General Public License as stated in the
[LICENSE](LICENSE):

```text
Copyright (c) 2026 Ari Gebhardt

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU Affero General Public License as published by the Free
Software Foundation, either version 3 of the License, or (at your option) any
later version.

This program is distributed in the hope that it will be useful, but WITHOUT
ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more
details.

You should have received a copy of the GNU Affero General Public License along
with this program. If not, see https://www.gnu.org/licenses/
```
