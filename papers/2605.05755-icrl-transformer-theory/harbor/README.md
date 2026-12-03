# Harbor task: reproduce Table 1 of arXiv 2605.05755 with seed 3

(draft, being written)

## Cost estimate for the x86 check (written before spending)

One oracle trial with `harbor run -e modal`: an 8-CPU / 16 GiB agent sandbox for about 10–20 min
(two single-threaded trainings; 4 min on the local arm64 CPU, 12–20 min per run on the 8-vCPU x86
machine of the reproduction), the image build, and a 1-CPU / 1 GiB verifier sandbox for under a
minute. At Modal's list prices, with the ~2x CPU billing factor measured on earlier Modal runs of
this repo, that is about $0.40, at most $1.50 if the run takes 45 min. Approved by the user on
2026-12-03.
