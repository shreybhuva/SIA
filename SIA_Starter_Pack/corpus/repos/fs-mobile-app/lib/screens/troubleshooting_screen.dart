import 'package:flutter/material.dart';
import '../services/api_client.dart';

class TroubleshootingScreen extends StatefulWidget {
  final String faultCode;
  const TroubleshootingScreen({super.key, required this.faultCode});
  @override
  State<TroubleshootingScreen> createState() => _TroubleshootingScreenState();
}

class _TroubleshootingScreenState extends State<TroubleshootingScreen> {
  int step = 0;
  List<dynamic> steps = [];

  @override
  void initState() {
    super.initState();
    ApiClient().troubleshootingSteps(widget.faultCode).then((r) => setState(() => steps = r['steps']));
  }

  @override
  Widget build(BuildContext context) {
    if (steps.isEmpty) return const Scaffold(body: Center(child: CircularProgressIndicator()));
    return Scaffold(
      appBar: AppBar(title: Text('Step ${step + 1} of ${steps.length}')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(children: [
          Text(steps[step]['instruction']),
          if (steps[step]['expected'] != null) Text('Expected: ${steps[step]['expected']}'),
          FilledButton(
              onPressed: step < steps.length - 1 ? () => setState(() => step++) : () => Navigator.pop(context),
              child: Text(step < steps.length - 1 ? 'Next' : 'Done')),
        ]),
      ),
    );
  }
}
