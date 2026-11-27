from experiments import compare_linear, compare_ode, compare_opt, compare_roots


def main() -> None:
    compare_roots.run()
    compare_ode.run()
    compare_linear.run()
    compare_opt.run()
    print("\nAll experiments completed. Figures saved to results/figures/")


if __name__ == "__main__":
    main()