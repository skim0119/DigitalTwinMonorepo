"""Communication test only. Run explicitly to access the board."""

from client_session import connect, directory, stream


def smoke():
    brain = connect()

    def display(i, result):
        if i < 5 or i % 10 == 9:
            print("Tick", result.network_tick, result.output)

    return stream(
        brain,
        "recurrent_lif",
        100,
        lambda i: [1.0, -0.5, 0.3, 0.8, -1.0, 0.2],
        display,
        directory(),
    )


if __name__ == "__main__":
    smoke()
