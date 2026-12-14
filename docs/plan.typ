#import "@preview/cheq:0.2.2": checklist
#show: checklist

= Plan

- [x] implement carroll25's training pipeline for 172k model
- [ ] run training pipeline for 3Ms with 172k model
- [ ] research/decide on which gpu cloud provider to use for larger training
  runs
- [ ] implement trajectory PCA analysis from carroll25. done ex-post from
  training
- [ ] test PCA locally
- [ ] implement LLC SGLD complexity based estimate from carroll25. done ex-post
  from training
- [ ] test LLC analysis locally
- [ ] implement "finetuning" idea where ... need to do more thinking exactly
  what this will look like
- [ ] test that finetuning locally
- [ ] run larger run (more Ms? larger model?) + finetuning, store checkpoints
