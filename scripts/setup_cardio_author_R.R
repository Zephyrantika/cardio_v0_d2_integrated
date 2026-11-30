# Project-local dependencies; do not update other R libraries.
lib<-normalizePath('.external_envs/cardio_author_R_library',mustWork=FALSE)
dir.create(lib,recursive=TRUE,showWarnings=FALSE)
.libPaths(c(lib,.libPaths()))
options(timeout=180,repos=c(CRAN='https://cloud.r-project.org'),download.file.method='libcurl')
if (!requireNamespace('BiocManager',quietly=TRUE)) install.packages('BiocManager',lib=lib,type='binary')
if (!requireNamespace('MAST',quietly=TRUE)) install.packages('MAST',lib=lib,
  repos=c(BioCsoft='https://bioconductor.posit.co/packages/3.23/bioc',
          BioCann='https://bioconductor.posit.co/packages/3.23/data/annotation',
          BioCexp='https://bioconductor.posit.co/packages/3.23/data/experiment',CRAN='https://cloud.r-project.org'),
  dependencies=NA,type='binary',Ncpus=3)
suppressPackageStartupMessages(library(MAST))
cat('MAST version:',as.character(packageVersion('MAST')),'\n')
writeLines(capture.output(sessionInfo()),'data/interim/cardio_author_R_setup_sessionInfo.txt')
