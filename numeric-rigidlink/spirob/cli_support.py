import click


class VariadicCommand(click.Command):
    """Accept historical '--option a b' as well as repeated Click options."""

    def parse_args(self, ctx, args):
        variadic = {
            name
            for param in self.params
            if isinstance(param, click.Option) and param.multiple
            for name in param.opts
        }
        expanded = []
        i = 0
        while i < len(args):
            token = args[i]
            expanded.append(token)
            i += 1
            if token in variadic:
                if i >= len(args) or args[i].startswith("--"):
                    raise click.UsageError(f"{token} needs at least one value", ctx)
                expanded.append(args[i])
                i += 1
                while i < len(args) and not args[i].startswith("-"):
                    expanded.extend((token, args[i]))
                    i += 1
        return super().parse_args(ctx, expanded)
