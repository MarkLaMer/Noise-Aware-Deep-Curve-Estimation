# NA-DCE presentation script

Target about 20:00 (allowed 18:00 to 22:00), timed at 130 words per minute, a relaxed speaking pace, plus a 35-second demo clip on slide 19.
Each slide lists its speaker, its budget and the running time at the end of the slide. If you speak faster, you have slack; if you run long, slides 4, 12 and 16 are the easiest to shorten on the day.

## 1. Title and introductions

**Both** · 35s · ends at 0:35 · 69 words

BELLA: Hi everyone, I'm Bella Xu.
MARK: And I'm Mark Nistor. We're Group 8, and our project is NA-DCE: noise-aware, zero-reference low-light image enhancement.
BELLA: We'll show how a tiny network can brighten dark photos without ever seeing a well-lit example, why that makes noise much worse, and what happened when we tried to fix it with new training losses. I'll start with the problem and data, then Mark shows the method.

## 2. Dark photos are a noise problem, not just a brightness problem

**Bella** · 50s · ends at 1:25 · 113 words

Low-light images are dark, low in contrast, and above all noisy. On the left is a real image from the LOL dataset: the input is almost black, and when you brighten it you can see the scene, but you also see grain everywhere, especially in the darkest parts.
This matters beyond looks: phones, dashcams and security cameras shoot at night, and the models that use those images were mostly trained on daylight data.
The key point is on the right. Brightening is a multiplication. If a pixel is lifted twenty times to reach a normal level, its noise is multiplied by twenty as well. So the darker the region, the worse the noise.

## 3. Zero-DCE: enhancement without reference images

**Bella** · 70s · ends at 2:35 · 144 words

Supervised methods learn from pairs of dark and well-lit photos of the same scene, but those pairs are hard to collect.
Zero-DCE, from CVPR 2020, avoids pairs completely. A small CNN looks at the dark image and predicts, for every pixel, a brightening curve, which is applied eight times. It is trained only with losses that score the output itself: is it well exposed, are the colours balanced, is local structure preserved. So it learns from dark images alone, with about 79 thousand parameters.
Its blind spot is that none of those losses knows about noise. Our research question: can we make noise amplification costly inside the same framework, without clean references and without adding a denoising network?
We fixed two success criteria in advance: darkest-region noise at most that of the official Zero-DCE checkpoint, and PSNR within half a decibel of our baseline.

## 4. Where NA-DCE sits in the literature

**Bella** · 60s · ends at 3:35 · 118 words

The related work splits along two questions: does a method need paired data, and does it model noise?
On the left are supervised methods. RetinexNet, which introduced the LOL dataset, SNR-Aware, which uses darkness to predict noise, and MIRNet and the diffusion model DiffLL reach much higher PSNR, but all need paired data.
On the right are reference-free methods. Zero-DCE, Zero-DCE++, RUAS and SCI all ignore noise. The closest work, ZLEN and ZERO-IG, do handle noise without references, but each adds an extra network or denoising stage.
NA-DCE keeps exactly the same tiny network and inference cost and changes only what it is trained to minimise. The denoising idea we borrow comes from Neighbor2Neighbor, which Mark will explain.

## 5. Data: LOL v1, used without its references

**Bella** · 55s · ends at 4:30 · 112 words

We use LOL version 1: 485 training pairs and 15 test pairs, each a scene shot at low and normal exposure.
Because our method is zero-reference, training uses only the dark half. Images are resized to 256 by 256, with no augmentation.
To avoid test leakage, we held out every tenth training image, 49 in total, as validation. Their references are used only to choose the weights of our new losses. We then retrained the final models on all 485 images with three seeds and evaluated each one exactly once on the test set, plus 247 extra LOL-v2 pairs. Every number we show is a mean and standard deviation over three seeds.

## 6. First, we validated the reproduction and the evaluator

**Bella** · 50s · ends at 5:20 · 101 words

Before changing anything, we needed a baseline we could trust. We implemented Zero-DCE from scratch and ran the official checkpoint through our own evaluation code. It reproduces the published PSNR of 14.86 and SSIM of 0.562 exactly, so our metrics match the literature.
Our own model, trained on LOL with three seeds, gets about the same PSNR and a slightly lower SSIM.
But we also found the number that motivates the project: in the darkest regions, our baseline is about 8.8 times noisier than the real well-lit photo, versus about 3.2 for the official checkpoint. Mark will now explain the model.

## 7. DCE-Net: a 7-layer curve estimator

**Mark** · 55s · ends at 6:15 · 106 words

Thanks Bella. This is DCE-Net, the network inside both Zero-DCE and our method. It's seven 3 by 3 convolutions with 32 channels and ReLU, and no pooling or striding, so every pixel gets its own curve and any image size works.
The red arrows are skip connections: like a U-Net without the down-sampling, early features are concatenated into the later layers, so fine detail reaches the output.
The last layer outputs 24 channels through a tanh: eight iterations times three colour channels of curve parameters, each kept between minus one and one. We'll see on the next slide why that bound matters. In total, 79,416 parameters.

## 8. Curves: brightening by iteration, and why noise explodes

**Mark** · 60s · ends at 7:15 · 124 words

Each step applies this curve: the new intensity is I plus A times I times one minus I. It maps zero to zero and one to one, and because A stays between minus one and one, it is always increasing, so brightness order is preserved.
One step can only brighten so much, so it's applied eight times with different parameter maps, which can lift very dark values to mid-grey.
And here is the core problem: the slope of the curve near black. Each step can double the slope, so after eight steps a dark pixel's noise can be multiplied by up to 256. The bottom plot shows it on a flat wall: a tiny wiggle in the input becomes a big wiggle after brightening.

## 9. Baseline loss: four non-reference terms

**Mark** · 45s · ends at 8:00 · 94 words

The baseline uses four losses, with the weights from the official code. Spatial consistency keeps the contrast between neighbouring regions. Exposure pushes every 16 by 16 patch towards a brightness of 0.6. Colour constancy balances the average red, green and blue. And illumination smoothness is a total-variation penalty on the curve maps.
Notice that nothing here looks at noise. The smoothness term smooths the curve parameters, not the image, so a smooth curve can still multiply noise. And the exposure term rewards brightening the darkest pixels most, which is exactly where noise is worst.

## 10. Measuring the problem: noise by input darkness

**Mark** · 55s · ends at 8:55 · 116 words

To fix noise we first had to measure it, and PSNR doesn't do that well. We cut each test image into 20 by 20 patches and keep the 30 percent flattest ones, judged on the well-lit reference, because in a flat patch any variation is noise rather than texture. Noise in a patch is what remains after subtracting a blurred copy.
Excess noise is the output's noise divided by the reference photo's noise, so one means as clean as the real photo. Then we sort patches into five bins by how dark the input was.
For our baseline, excess noise grows steadily with darkness, reaching about 8.8 in the darkest bin. That is our main target.

## 11. NA-DCE: three noise-aware terms, still zero-reference

**Mark** · 105s · ends at 10:40 · 213 words

Here's our method: three new loss terms, each weighted by a darkness map from the input, close to one in black regions and close to zero in bright ones.
First, gated total variation: instead of smoothing the curve maps, we penalise pixel-to-pixel changes in the output, mostly where the input was dark.
Second, neighbour consistency, from Neighbor2Neighbor. From every 2 by 2 block we take two neighbouring pixels, giving two half-size images with the same content but independent noise. The enhanced version of one must predict the enhanced image at the neighbouring pixel. Since that noise is independent, the only way to match on average is to remove it.
Third, a gain cap. Using the chain rule through the eight curve steps, we compute each pixel's exact slope, which is its noise gain, and penalise gains above 8 in dark regions.
There's one trap: any of these terms can lower noise by simply brightening less, and a darker image is automatically less noisy. So we also trained an exposure-only control, the plain baseline with a lower exposure target that ends up exactly as bright as NA-DCE. Comparing against it shows how much noise we removed beyond being darker.
None of this adds parameters or inference cost, and all weights were chosen on validation.

## 12. Training setup

**Mark** · 35s · ends at 11:15 · 66 words

Training follows the official recipe: Adam, learning rate 10 to the minus 4, batch size 8, 100 epochs, about ten minutes per run on a laptop GPU.
We retrained seven configurations with three seeds each: the baseline, the exposure-only control, each new term on its own, all three together, which we call NA-DCE, and a stronger variant, NA-DCE-S. Bella will now take you through what happened.

## 13. Main results on LOL eval15

**Bella** · 75s · ends at 12:30 · 147 words

Here are the main results. The top rows are published numbers; below them, models we evaluated ourselves with the same code, averaged over three seeds.
Our Zero-DCE reproduction gets 14.96 decibels, about the same as the official checkpoint. NA-DCE reaches 18.24, a gain of about 3.3, with SSIM up to 0.562 and LPIPS down to 0.352, and darkest-region excess noise falls from 8.8 to 4.8.
But look at the exposure-only row. Just lowering the exposure target already gains 2.7 decibels, because our baseline over-brightens. So most of the PSNR gain is exposure, but NA-DCE still beats that control on every metric at the same brightness.
On 247 harder LOL-v2 pairs that no model ever saw, the noise reduction carries over, but the PSNR margin does not: NA-DCE beats our baseline, but not the exposure-only control. So on new data we claim cleaner dark regions, not higher PSNR.

## 14. Is it just darker? Noise vs. brightness

**Bella** · 55s · ends at 13:25 · 115 words

This is the most important plot in our project. Each point is a model: output brightness on the x-axis, darkest-region noise on the y-axis. The grey points only change the exposure target, and the dashed line through them shows how much noise you lose just by being darker.
At the midterm the official checkpoint looked much cleaner than ours, and matching it was one of our goals. It turns out it sits right on this line: its lower noise is explained by its much darker output, not by better noise handling.
All of our noise terms sit clearly below the line. NA-DCE is about one and a half units cleaner than an equally bright model.

## 15. Noise by darkness: before and after

**Bella** · 35s · ends at 14:00 · 68 words

Here is excess noise by input darkness, darkest on the left. The baseline's noise grows as inputs get darker, reaching about 8.8. NA-DCE cuts the darkest bin to about 4.8, while the brighter bins barely move.
That is what we designed: the darkness weight is close to one in black regions and almost zero above thirty percent brightness, so the losses act only where noise is amplified most.

## 16. Ablation: what each term does

**Mark** · 60s · ends at 15:00 · 129 words

The ablation adds each term on its own; compare each to the exposure-only row, the fair reference at similar brightness.
Gated TV helps, but it's the weakest term and the least stable across seeds. Neighbour consistency gives the best PSNR, 18.25. The gain cap removes the most noise, down to 4.43. It's also the simplest idea: penalise the exact slope of the curve where the input is dark, which is the mechanism that amplifies noise in the first place.
Combining all three doesn't add up: the terms overlap, and NA-DCE lands between neighbour consistency and the gain cap. The stronger NA-DCE-S reaches 3.77.
And the adaptive exposure target we planned at the midterm did no better than a fixed lower target, so we report it as a negative result.

## 17. Before and after

**Bella** · 45s · ends at 15:45 · 95 words

Here are four test images: the dark input, the official checkpoint, our Zero-DCE, the exposure-only control, NA-DCE, and the real well-lit photo, with each image's PSNR in the corner.
The top two rows are very dark scenes. Our baseline brightens them most and gets closest to the reference brightness, but it's visibly grainy. NA-DCE is smoother but a bit darker.
The bottom two rows are scenes whose real photo is fairly dim. There, every model we trained over-brightens, and the darker official model scores best. We come back to both effects in the failure analysis.

## 18. Zoomed in: the darkest flat region

**Mark** · 30s · ends at 16:15 · 62 words

This zooms into the darkest flat region of image 665, the gold box; the input is multiplied by eight so you can see it. Measured noise drops from 16.5 for our baseline to 11.3 for the exposure-only control and 8.0 for NA-DCE, against 4.8 for the real photo. The grain that remains is weaker, and edges like the cabinet corner stay sharp.

## 19. Demo: the NA-DCE desktop app

**Mark** · 75s including a 35s clip · ends at 17:30 · 68 words

To make the work usable, we packaged it as a Windows app. You open any photo, pick NA-DCE, our Zero-DCE, or the official weights, and drag the slider to compare before and after; strength and colour update live.
The model and its curve steps are exported to one ONNX file of about 300 kilobytes, so the app runs on the CPU without PyTorch, in a 45 megabyte executable.
[PLAY 30 to 35 SECOND SCREEN RECORDING: open a night photo, drag the slider, switch to the baseline and back, zoom on a dark area.]

## 20. Failure analysis

**Mark** · 70s · ends at 18:40 · 154 words

Three failure modes stood out, each with a fix we would try next.
First, the darkest scenes are under-exposed. For images 23, 55 and 665, NA-DCE outputs about a third of full brightness where the real photos are around half, and it loses three to four and a half decibels to the baseline. That is the price of the gain cap. A fix is to let the user set the target, as the app's strength slider already does.
Second, dim scenes get over-exposed. Image 179's real photo is quite dark, but the exposure loss pushes every scene to the same target, and input brightness doesn't predict the right level. A learned, scene-level exposure prior could address this.
Third, mid-tone noise is untouched, because the darkness weight is nearly zero there, and local colour casts survive because the colour loss only balances whole-image averages. A gentler weight and a local colour loss would target these.

## 21. Limitations, conclusions and future work

**Bella** · 60s · ends at 19:40 · 125 words

To sum up: we asked whether Zero-DCE's noise amplification could be reduced with training losses alone, without references or extra networks. It can. Three darkness-weighted terms, with the gain cap the most effective, improve PSNR by about 3.3 decibels and roughly halve the noise in the darkest regions, at no extra inference cost, and a brightness-matched control shows the noise reduction is real.
Our limitations: the main test set has only fifteen images; on LOL-v2 the PSNR margin over the control did not hold; we trained only on LOL; and we dropped the detection and user studies we proposed, for lack of time.
Next, we'd want a model of how bright a scene should be, and to test whether cleaner images help an object detector.

## 22. Contributions, AI use and references

**Both** · 40s · ends at 20:20 · 84 words

BELLA: Our work was split evenly. I coordinated the project and submission, led the literature review, did the qualitative and failure analysis, and much of the report writing.
MARK: I implemented the model, losses, training, evaluation and noise measure, ran the experiments, and built the desktop app.
BELLA: We used Claude as a supporting tool for literature checks, debugging, parts of the final code and drafting text, and we ran and verified every experiment ourselves. The code, models and app are on our GitHub.
MARK: Thanks for watching.
