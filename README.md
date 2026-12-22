# Rawdogging an LLM

This is a little project I developed to learn how an LLM works from first
principles. In the [chungus](chungus.ipynb) Jupyter notebook, I implement a
complete LLM based on the Transformer architecture from scratch, without using
library transformer blocks and only using PyTorch for fundamental mathematical
operations, GPU acceleration, and automatic differentiating for backpropogation.
All of the math relevant to the transformer architecture is implemented by hand
while watching the excellent
[3Blue](https://www.youtube.com/watch?v=wjZofJX0v4M&t=71s)
[1Brown](https://www.youtube.com/watch?v=eMlx5fFNoYc&t=960s)
[videos](https://www.youtube.com/watch?v=9-Jl0dxWQs8&t=908s&pp=ugUHEgVlbi1VUw%3D%3D)
on the topic.

The LLM is trained on a corpus of my own personal Discord messages from over the
years, hence why the data and weights are not publicly available on the repo,
and the output cells of the notebook are also stripped.

However, here are the results:

- My model ended up being 11.03M parameters
- with a best validation loss of 1.4803 at training step 6,750

And here are some sample generations:

I gave the model one word (in bold) and let it write the rest.

> **Hello** is the scaling really solo far
>
> he is a bunch of as i am not getting into any person that are all of the main to his starts part<br>
> i think it might be the room after if i get into<br>
> i dont wanna do it at me or smth<br>
> i can tell him there's no way to do it after i got the same<br>
> im not gonna try anymore anything about it<br>
> it doesnt matter anymore<br>
> im not gonna give af this personality of you to see your reason<br>
> it's not as for you to get a b and applied for a straight and the lab of the bottom people that i

> **Python**<br>
> its a 500 minute last with the stand part of the past thing the mass<br>
> but it doesnt matter if the documentation that was a movie data rate of college<br>
> what else you get the entire paragraph of your essay are mad at ur classes to in a really so impossible to the entire part of the motion of the package of exists<br>
> but it doesnt matter anymore<br>
> and it's already even got scioly a huge scale scaling scioly i can get that i still had a college scioly was like a college app essay and how to do it<br>
> what is

> **Chat** is a full school though<br>
> I’ll like the back there the real be able to beat the line of the entirety of the parts that the problem the document to the other ones in the problem that one was too much<br>
> I lowkey tried to the data the same time the last time the problem and still don't let the last started that the physics part<br>
> I don't wanna give my sink any off it around 1 minutes<br>
> I can find the morning around it out<br>
> It is the one time i got the screwed on it too<br>
> I can actually think the scaret of

Spelling is mostly fine, and it looks like it's getting the short choppy vibe of
Discord messages pretty on-point. It does have some problems with English
coherency and grammar, though, but that's to be expected with an 11M parameter
model trained on 2.97M tokens of data.

## What's Next?

- Implement byte-pair encoding tokenization
- To improve coherency, perhaps train on a more high-quality dataset such as
TinyStories and fine-tune on my Discord dataset instead.
- Experiment with things like RoPE for positional encoding, GELU in the
feed-forward network, and messing around with hyperparameters to see how that
affects the model.
- KV caching to improve model efficency.
