from experiments import compare_fp, compare_linear, compare_ode, compare_opt, compare_roots


def main() -> None:
    compare_roots.run()
    compare_ode.run()
    compare_linear.run()
    compare_opt.run()
    compare_fp.run()
    print("\nAll experiments finished. Plots saved in results/figures/")


if __name__ == "__main__":
    main()