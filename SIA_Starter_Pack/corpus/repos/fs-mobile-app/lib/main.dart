import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'services/sync_queue.dart';
import 'screens/job_list_screen.dart';

void main() {
  runApp(
    ChangeNotifierProvider(create: (_) => SyncQueue()..start(), child: const FieldTechApp()),
  );
}

class FieldTechApp extends StatelessWidget {
  const FieldTechApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Lumen Field Tech',
      theme: ThemeData(colorSchemeSeed: const Color(0xFF0F8B8D), useMaterial3: true),
      home: const JobListScreen(),
    );
  }
}
