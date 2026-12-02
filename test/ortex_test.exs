defmodule OrtexTest do
  use ExUnit.Case
  doctest Ortex

  test "an explicit intra-op thread count preserves model outputs" do
    path = "./models/tinymodel.onnx"
    inputs = {Nx.broadcast(Nx.tensor(0, type: :s32), {1, 100}), Nx.broadcast(0.0, {1, 100})}

    output_bytes = fn model ->
      model |> Ortex.run(inputs) |> Tuple.to_list() |> Enum.map(&Nx.to_binary/1)
    end

    expected = output_bytes.(Ortex.load(path, [:cpu], 3))

    for threads <- [0, 1, 2] do
      assert output_bytes.(Ortex.load(path, [:cpu], 3, threads)) == expected
    end
  end

  test "invalid intra-op thread counts are rejected at load time" do
    for threads <- [-1, 0.5, "1", 2_147_483_648] do
      assert_raise ArgumentError, fn ->
        Ortex.load("./models/tinymodel.onnx", [:cpu], 3, threads)
      end
    end
  end

  @tag :resnet50
  test "resnet50" do
    model = Ortex.load("./models/resnet50.onnx")

    input = Nx.broadcast(0.0, {1, 3, 224, 224})
    {output} = Ortex.run(model, {input})
    argmax = output |> Nx.backend_transfer() |> Nx.argmax(axis: 1)

    assert argmax == Nx.tensor([499])
  end

  @tag :resnet50
  test "Nx.Serving with resnet50" do
    model = Ortex.load("./models/resnet50.onnx")

    serving = Nx.Serving.new(Ortex.Serving, model)
    batch = Nx.Batch.stack([{Nx.broadcast(0.0, {3, 224, 224})}])
    {result} = Nx.Serving.run(serving, batch)
    assert result |> Nx.backend_transfer() |> Nx.argmax(axis: 1) == Nx.tensor([499])
  end

  test "Nx.Serving with tinymodel" do
    model = Ortex.load("./models/tinymodel.onnx")

    serving = Nx.Serving.new(Ortex.Serving, model)

    # Create a batch of size 3 with {int32, float32} inputs
    batch =
      Nx.Batch.stack([
        {Nx.broadcast(0, {100}) |> Nx.as_type(:s32),
         Nx.broadcast(0.0, {100}) |> Nx.as_type(:f32)},
        {Nx.broadcast(1, {100}) |> Nx.as_type(:s32),
         Nx.broadcast(1.0, {100}) |> Nx.as_type(:f32)},
        {Nx.broadcast(2, {100}) |> Nx.as_type(:s32), Nx.broadcast(2.0, {100}) |> Nx.as_type(:f32)}
      ])

    {%Nx.Tensor{shape: {3, 10}}, %Nx.Tensor{shape: {3, 10}}, %Nx.Tensor{shape: {3, 10}}} =
      Nx.Serving.run(serving, batch)
  end
end
